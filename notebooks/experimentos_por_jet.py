"""
experimentos_por_jet.py

Búsqueda + evaluación + ensembles + explicabilidad por subset de PRI_jet_num.

Diseño con conjunto de holdout estratificado (no se toca durante búsqueda):
    1. Split estratificado del training en DEV (80%) y HOLDOUT (20%).
    2. Toda la búsqueda de hp, OOF y selección de threshold sobre DEV.
    3. Métricas finales reportadas sobre HOLDOUT (refit del best_estimator
       sobre DEV completo, evaluación una sola vez en HOLDOUT).
    4. Para Kaggle: refit final sobre DEV+HOLDOUT (todo el training) y
       persistencia en *_full.joblib + submission_config.json.

Características:
    - Manejo del peso relativo (Weight) vía sample_weight en fit (no leakage).
    - Manejo del desbalance: class_weight (DT/RF), scale_pos_weight (XGB)
      en el grid; sample_weight para los que no exponen class_weight.
    - return_train_score=True → diagnóstico de overfitting (train_val_gap).
    - Métricas múltiples en cada fila: AP, ROC AUC, F1/P/R al threshold óptimo,
      log_loss, AMS, plus mismas métricas sobre holdout.
    - Soft voting (3 esquemas) + stacking manual (logreg meta sobre OOF probas).
    - SHAP global (mean |SHAP| + bar + beeswarm) y SHAP por predicción
      individual (waterfall) para 4 casos: top_signal, top_background,
      worst_FP, worst_FN.
    - Modelos: DecisionTree, RandomForest, GradientBoosting, XGBoost, AdaBoost.
      No incluye LogisticRegression como base; LogReg solo aparece como
      meta-learner del stacking.

Uso:
    python notebooks/experimentos_por_jet.py *> notebooks/exp_por_jet.log
    python notebooks/submit.py    # genera submission.csv usando los _full
"""

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from time import perf_counter

# ------------------------------------------------------------
# sys.path para importar utils.py desde la raíz del repo
# ------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (REPO_ROOT, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*log1p.*")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression  # solo como meta del stacking
from sklearn.metrics import (
    f1_score,
    get_scorer,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_predict,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils import ams_score, get_stratified_folds

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[warn] shap no instalado — se omite la sección de explicabilidad.")
    print("       instalá con: pip install shap")


# ============================================================
# Config
# ============================================================
RAND_STATE = 42
N_ITER = 15
CV_SPLITS = 5
SEARCH_N_JOBS = -1
SCORER = get_scorer("average_precision")

HOLDOUT_SIZE = 0.20            # 20% para evaluación final unbiased
TOP_K_FOR_VOTING = 3           # cuántos modelos top entran al ensemble por jet
SHAP_SAMPLE_SIZE = 1000        # filas para SHAP global

DATA_PATH = REPO_ROOT / "data" / "training.csv"
OUTPUT_DIR = SCRIPT_DIR / "resultados_por_jet"
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = OUTPUT_DIR / "modelos"
MODELS_DIR.mkdir(exist_ok=True)
SHAP_DIR = OUTPUT_DIR / "shap"
SHAP_DIR.mkdir(exist_ok=True)
SUBMIT_CONFIG_PATH = OUTPUT_DIR / "submission_config.json"


# ============================================================
# Helpers de presentación
# ============================================================
def _stringify(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return round(float(v), 5)
    if isinstance(v, float):
        return round(v, 5)
    if isinstance(v, FunctionTransformer):
        f = getattr(v, "func", None)
        if f is not None and hasattr(f, "__name__"):
            return f"FT({f.__name__})"
        return "FT(identity)"
    if isinstance(v, SimpleImputer):
        return f"SimpleImputer({v.strategy}, mv={v.missing_values})"
    if isinstance(v, (StandardScaler, RobustScaler)):
        return v.__class__.__name__
    return v


def split_params(best_params):
    model_p, pipe_p = {}, {}
    for k, v in best_params.items():
        sv = _stringify(v)
        if k.startswith("model__"):
            model_p[k.replace("model__", "", 1)] = sv
        else:
            pipe_p[k] = sv
    return model_p, pipe_p


def params_to_str(d):
    if not d:
        return ""
    return "; ".join(f"{k}={v}" for k, v in sorted(d.items()))


def _select(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


# ============================================================
# Métricas
# ============================================================
def metrics_at_threshold(y, proba, weights, thr):
    """Suite de métricas a un threshold dado, sobre y/proba/weights."""
    y_pred = (proba >= thr).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y, proba)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7))),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
    }
    try:
        out["ams"] = float(ams_score(y, y_pred, weights=weights))
    except ValueError:
        out["ams"] = float("nan")
    return out


def buscar_threshold_y_ams(y, proba_oof, weights, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 50)
    best_ams, best_thr = -np.inf, 0.5
    for t in thresholds:
        y_pred = (proba_oof >= t).astype(int)
        try:
            a = ams_score(y, y_pred, weights=weights)
        except ValueError:
            continue
        if a > best_ams:
            best_ams = a
            best_thr = float(t)
    y_pred_05 = (proba_oof >= 0.5).astype(int)
    try:
        ams_05 = ams_score(y, y_pred_05, weights=weights)
    except ValueError:
        ams_05 = float("nan")
    return float(best_ams), best_thr, float(ams_05)


# ============================================================
# Datos
# ============================================================
def cargar_datos():
    print(f"[data] cargando {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, index_col="EventId")
    Y = (df["Label"] == "s").astype(int)
    weights = df["Weight"].to_numpy(dtype=float)
    X = df.drop(columns=["Label", "Weight"])
    print(f"[data] X={X.shape} | positivos={Y.mean():.3f}")
    return X, Y, weights


def split_dev_holdout(X, Y, weights):
    """Split global estratificado en dev/holdout. weights se reordenan
    por índices posicionales (no leakage: sigue siendo el peso de cada evento)."""
    idx_all = np.arange(len(X))
    idx_dev, idx_hold = train_test_split(
        idx_all,
        test_size=HOLDOUT_SIZE,
        stratify=Y.to_numpy(),
        random_state=RAND_STATE,
    )
    return {
        "X_dev": X.iloc[idx_dev],
        "y_dev": Y.iloc[idx_dev],
        "w_dev": weights[idx_dev],
        "X_hold": X.iloc[idx_hold],
        "y_hold": Y.iloc[idx_hold],
        "w_hold": weights[idx_hold],
    }


def split_by_jet(X, y, weights):
    """Slicea X/y/weights por valor de PRI_jet_num en 4 subsets."""
    splits = {}
    for jet in (0, 1, 2, 3):
        mask = (X["PRI_jet_num"] == jet).to_numpy()
        splits[jet] = {"X": X[mask], "y": y[mask], "w": weights[mask]}
    return splits


# ============================================================
# Preprocesamiento por jet
# ============================================================
def detectar_drops_y_groups(X_jet):
    drops_estructurales = [c for c in X_jet.columns if (X_jet[c] == -999).all()]
    X_clean = X_jet.drop(columns=drops_estructurales)

    drop_cols, log1p_cols, standard_cols = [], [], []
    for col in X_clean.columns:
        s = X_clean[col].dropna()
        if len(s) == 0:
            drop_cols.append(col)
            continue
        if s.nunique() <= 1 or s.var() <= 1e-8:
            drop_cols.append(col)
            continue
        if (s == 0).mean() >= 0.98:
            drop_cols.append(col)
            continue
        is_binary = s.nunique() <= 2 and set(s.unique()).issubset({0, 1})
        skew_val = s.skew()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outlier_ratio = (
            ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() if iqr > 0 else 0.0
        )
        if s.min() >= 0 and not is_binary and (skew_val > 1.0 or outlier_ratio > 0.10):
            log1p_cols.append(col)
        else:
            standard_cols.append(col)

    return {
        "drops_estructurales": drops_estructurales,
        "drop_cols": drop_cols,
        "log1p_cols": log1p_cols,
        "standard_cols": standard_cols,
        "X_clean": X_clean,
    }


def build_preprocessor_jet(column_groups, scalers=False):
    drop_cols = column_groups["drop_cols"]
    log1p_cols = column_groups["log1p_cols"]
    standard_cols = column_groups["standard_cols"]

    skewed_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("transformer", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])
    standard_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])
    impute_mass_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", missing_values=-999)),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])

    return ColumnTransformer(
        transformers=[
            ("drop", "drop", drop_cols),
            ("nan", impute_mass_pipe, ["DER_mass_MMC"]),
            ("skewed", skewed_pipe, log1p_cols),
            ("standard", standard_pipe, standard_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ============================================================
# Param grids con manejo de desbalance
# ============================================================
log1p_t = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
sqrt_t = FunctionTransformer(np.sqrt, feature_names_out="one-to-one")


def _identity(x):
    return x


identity_t = FunctionTransformer(_identity, feature_names_out="one-to-one")

param_grid_pipe_no_scale = {
    "preprocessor__skewed__transformer": [log1p_t, sqrt_t, identity_t],
    "preprocessor__skewed__imputer": [
        SimpleImputer(missing_values=-999, strategy="median"),
    ],
}

decision_tree_grid = {
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": randint(2, 31),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__ccp_alpha": loguniform(1e-5, 1e-1),
    "model__class_weight": [None, "balanced"],
}
gb_grid = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 3e-1),
    "model__max_depth": randint(2, 8),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__subsample": uniform(0.5, 0.5),
    "model__max_features": [None, "sqrt", "log2"],
}
rf_grid = {
    "model__n_estimators": randint(100, 401),
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": [None] + list(range(3, 31)),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__bootstrap": [True, False],
    "model__ccp_alpha": loguniform(1e-5, 1e-2),
    "model__class_weight": [None, "balanced", "balanced_subsample"],
}
xgb_grid_template = {
    "model__n_estimators": randint(50, 501),
    "model__learning_rate": loguniform(1e-3, 3e-1),
    "model__max_depth": randint(2, 11),
    "model__min_child_weight": randint(1, 11),
    "model__subsample": uniform(0.5, 0.5),
    "model__colsample_bytree": uniform(0.5, 0.5),
    "model__gamma": loguniform(1e-4, 1e1),
    "model__reg_alpha": loguniform(1e-5, 1e1),
    "model__reg_lambda": loguniform(1e-3, 1e2),
}
ada_grid = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 1.0),
}

# Red feed-forward: MLPClassifier de sklearn. Necesita features escaladas;
# regulariza vía alpha (L2) y early_stopping. No acepta sample_weight, así
# que la rama "con sample_weight" del OOF caerá al except y se reportará nan
# (la estrategia ganadora será no_weight para este modelo).
mlp_grid = {
    "model__hidden_layer_sizes": [
        (32,), (64,), (128,),
        (64, 32), (128, 64), (128, 64, 32),
    ],
    "model__activation": ["relu", "tanh"],
    "model__alpha": loguniform(1e-5, 1e-1),                 # L2
    "model__learning_rate_init": loguniform(1e-4, 1e-2),
    "model__batch_size": [128, 256, "auto"],
    "model__early_stopping": [True],
    "model__validation_fraction": [0.1],
    "model__n_iter_no_change": [10],
    "model__max_iter": [200],
}


def get_models_grids(y_jet):
    """Set de modelos + grids. Devuelve tuplas (name, estimator, grid, needs_scaling).
    needs_scaling=True monta StandardScaler en el preprocesador (necesario para MLP).
    Ajusta scale_pos_weight de XGBoost a la proporción local de positivos."""
    n_pos = int((y_jet == 1).sum())
    n_neg = int((y_jet == 0).sum())
    spw = n_neg / max(n_pos, 1)

    xgb_grid = dict(xgb_grid_template)
    xgb_grid["model__scale_pos_weight"] = [1.0, round(spw, 3), round(spw / 2, 3)]

    return [
        ("decision_tree", DecisionTreeClassifier(random_state=RAND_STATE), decision_tree_grid, False),
        ("random_forest", RandomForestClassifier(random_state=RAND_STATE, n_jobs=1), rf_grid, False),
        ("gradient_boosting", GradientBoostingClassifier(random_state=RAND_STATE), gb_grid, False),
        ("xgboost", XGBClassifier(random_state=RAND_STATE, eval_metric="logloss", n_jobs=1, tree_method="hist"), xgb_grid, False),
        ("adaboost", AdaBoostClassifier(random_state=RAND_STATE), ada_grid, False),
        ("mlp", MLPClassifier(random_state=RAND_STATE), mlp_grid, True),
    ]


# ============================================================
# CV manual
# ============================================================
def _resample_by_weight(X, y, weights, rng):
    """Sampling con reemplazo: cada fila aparece con frecuencia ∝ weight.
    Equivale a sample_weight para modelos cuyo .fit() no lo acepta (MLP)."""
    p = weights / weights.sum()
    idx = rng.choice(len(X), size=len(X), p=p, replace=True)
    Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
    ys = y[idx]
    return Xs, ys


def cv_oof_proba(estimator, X, y, weights, folds, weight_strategy="none"):
    """CV manual: refit por fold y devuelve probas OOF.
    weight_strategy ∈ {'none', 'sample_weight', 'weight_sampled'}."""
    proba_oof = np.empty(len(y), dtype=float)
    rng = np.random.default_rng(RAND_STATE)
    for fold_i, (train_idx, val_idx) in enumerate(folds, start=1):
        est = clone(estimator)
        Xt = _select(X, train_idx)
        yt = y[train_idx]
        if weight_strategy == "sample_weight":
            wt = weights[train_idx]
            est.fit(Xt, yt, model__sample_weight=wt)
        elif weight_strategy == "weight_sampled":
            wt = weights[train_idx]
            Xs, ys = _resample_by_weight(Xt, yt, wt, rng)
            est.fit(Xs, ys)
        else:
            est.fit(Xt, yt)
        proba_oof[val_idx] = est.predict_proba(_select(X, val_idx))[:, 1]
        print(f"      fold {fold_i}/{len(folds)} ok", flush=True)
    return proba_oof


def fit_full(pipe, X, y, weights, weight_strategy="none"):
    """Refit del pipeline sobre X completo según la estrategia de pesos."""
    pipe = clone(pipe)
    if weight_strategy == "sample_weight":
        pipe.fit(X, y, model__sample_weight=weights)
    elif weight_strategy == "weight_sampled":
        rng = np.random.default_rng(RAND_STATE)
        Xs, ys = _resample_by_weight(X, y, weights, rng)
        pipe.fit(Xs, ys)
    else:
        pipe.fit(X, y)
    return pipe


def evaluate_holdout(pipe, X_hold, y_hold, w_hold, thr):
    """Predict_proba sobre holdout y métricas al threshold dado."""
    proba_hold = pipe.predict_proba(X_hold)[:, 1]
    m = metrics_at_threshold(y_hold, proba_hold, w_hold, thr)
    return {f"holdout_{k}": v for k, v in m.items()}, proba_hold


# ============================================================
# Soft Voting
# ============================================================
def run_voting_ensemble(
    jet_idx, df_models, proba_oof_por_modelo, y_dev, w_dev,
    pipelines_por_modelo, train_strategy_por_modelo,
    X_dev_clean, X_hold_clean, y_hold, w_hold,
):
    """Soft voting con 3 esquemas de pesos sobre las probas OOF.
    Para holdout: refittea cada miembro sobre todo dev (con su strategy)
    y combina las probas en hold con los mismos pesos."""
    print(f"\n  [soft voting] top {TOP_K_FOR_VOTING} modelos", flush=True)
    top_k = df_models.head(TOP_K_FOR_VOTING)
    names = list(top_k["model"])

    # Probas OOF en dev
    probas_dev = np.stack([proba_oof_por_modelo[n] for n in names], axis=0)  # (K, N_dev)

    # Probas en holdout (refit en dev completo con la strategy de cada modelo)
    probas_hold = []
    for n in names:
        pipe = pipelines_por_modelo[n]
        strat = train_strategy_por_modelo[n]
        pipe_full = fit_full(pipe, X_dev_clean, y_dev, w_dev, weight_strategy=strat)
        probas_hold.append(pipe_full.predict_proba(X_hold_clean)[:, 1])
    probas_hold = np.stack(probas_hold, axis=0)  # (K, N_hold)

    aps = top_k["mean_ap_val"].to_numpy()
    amss = top_k["ams_best"].to_numpy()

    schemes = {
        "voting_uniform": np.ones(len(names)) / len(names),
        "voting_ap_weighted": aps / aps.sum(),
        "voting_ams_weighted": amss / amss.sum(),
    }

    rows = []
    holdout_probas = {}  # scheme -> (proba_hold_ens, thr_opt) para el ensemble global
    for scheme, w in schemes.items():
        proba_dev_ens = (w[:, None] * probas_dev).sum(axis=0)
        ams_opt, thr_opt, ams_05 = buscar_threshold_y_ams(y_dev, proba_dev_ens, w_dev)
        m_dev = metrics_at_threshold(y_dev, proba_dev_ens, w_dev, thr_opt)

        proba_hold_ens = (w[:, None] * probas_hold).sum(axis=0)
        m_hold = metrics_at_threshold(y_hold, proba_hold_ens, w_hold, thr_opt)
        m_hold_named = {f"holdout_{k}": v for k, v in m_hold.items()}
        holdout_probas[scheme] = (proba_hold_ens, thr_opt)

        print(f"    {scheme}: AMS_dev={ams_opt:.4f} | thr={thr_opt:.3f} | "
              f"AMS_hold={m_hold['ams']:.4f}", flush=True)

        rows.append({
            "jet": jet_idx,
            "scheme": scheme,
            "members": ", ".join(names),
            "weights": ", ".join(f"{n}={wi:.3f}" for n, wi in zip(names, w)),
            "ams_default_05": ams_05,
            "ams_optimal": ams_opt,
            "best_threshold": thr_opt,
            **{f"oof_{k}": v for k, v in m_dev.items()},
            **m_hold_named,
        })
    return rows, holdout_probas


# ============================================================
# Stacking manual: meta-LR sobre OOF probas de los top K
# ============================================================
def run_stacking_ensemble(
    jet_idx, df_models, proba_oof_por_modelo, y_dev, w_dev,
    pipelines_por_modelo, train_strategy_por_modelo,
    X_dev_clean, X_hold_clean, y_hold, w_hold, folds,
):
    """Stacking: features = probas OOF de los top K base learners (en dev),
    target = y_dev, meta = LogisticRegression. Para holdout: refit base
    sobre todo dev (con su strategy), genera probas en hold, las pasa al
    meta-LR refitteado sobre todas las OOF de dev."""
    print(f"\n  [stacking] meta-LR sobre OOF probas de top {TOP_K_FOR_VOTING}", flush=True)
    top_k = df_models.head(TOP_K_FOR_VOTING)
    names = list(top_k["model"])

    # Matriz de meta-features en dev (de OOF probas — sin leakage)
    meta_X_dev = np.column_stack([proba_oof_por_modelo[n] for n in names])

    # Meta-OOF para tunear threshold sin leakage
    meta = LogisticRegression(max_iter=2000, random_state=RAND_STATE)
    proba_meta_oof = cross_val_predict(
        meta, meta_X_dev, y_dev, cv=folds, method="predict_proba", n_jobs=1
    )[:, 1]
    ams_opt, thr_opt, ams_05 = buscar_threshold_y_ams(y_dev, proba_meta_oof, w_dev)
    m_dev = metrics_at_threshold(y_dev, proba_meta_oof, w_dev, thr_opt)

    # Refit del meta sobre todas las OOF probas
    meta.fit(meta_X_dev, y_dev)

    # Holdout: refit base sobre todo dev y generar probas hold
    probas_hold = []
    for n in names:
        pipe = pipelines_por_modelo[n]
        strat = train_strategy_por_modelo[n]
        pipe_full = fit_full(pipe, X_dev_clean, y_dev, w_dev, weight_strategy=strat)
        probas_hold.append(pipe_full.predict_proba(X_hold_clean)[:, 1])
    meta_X_hold = np.column_stack(probas_hold)
    proba_meta_hold = meta.predict_proba(meta_X_hold)[:, 1]
    m_hold = metrics_at_threshold(y_hold, proba_meta_hold, w_hold, thr_opt)
    m_hold_named = {f"holdout_{k}": v for k, v in m_hold.items()}

    coefs = ", ".join(f"{n}={c:.3f}" for n, c in zip(names, meta.coef_[0]))
    print(f"    stacking: AMS_dev={ams_opt:.4f} | thr={thr_opt:.3f} | "
          f"AMS_hold={m_hold['ams']:.4f} | coefs=[{coefs}]", flush=True)

    row = {
        "jet": jet_idx,
        "scheme": "stacking_meta_lr",
        "members": ", ".join(names),
        "meta_coefs": coefs,
        "meta_intercept": float(meta.intercept_[0]),
        "ams_default_05": ams_05,
        "ams_optimal": ams_opt,
        "best_threshold": thr_opt,
        **{f"oof_{k}": v for k, v in m_dev.items()},
        **m_hold_named,
    }
    return row, proba_meta_hold, thr_opt


# ============================================================
# SHAP
# ============================================================
def run_shap_for_best(jet_idx, model_name, pipe_full_data, X_full, y_full, w_full):
    """SHAP TreeExplainer sobre el modelo refit en TODOS los datos.
    Genera global (mean |SHAP|) + 4 waterfalls individuales:
    top_signal, top_background, worst_FP, worst_FN."""
    print(f"\n  [shap] {model_name}", flush=True)
    try:
        preproc = pipe_full_data.named_steps["preprocessor"]
        model = pipe_full_data.named_steps["model"]

        X_t = preproc.transform(X_full)
        feature_names = list(preproc.get_feature_names_out())

        rng = np.random.default_rng(RAND_STATE)
        n_sample = min(SHAP_SAMPLE_SIZE, len(X_t))
        idx = rng.choice(len(X_t), size=n_sample, replace=False)
        X_sample = X_t[idx]
        y_sample = y_full[idx]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Normalizar a la clase positiva.
        if isinstance(shap_values, list) and len(shap_values) == 2:
            sv = shap_values[1]
            base_value = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
            sv = shap_values[:, :, 1]
            base_value = explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value
        else:
            sv = shap_values
            base_value = explainer.expected_value

        # CSV con feature importance global
        importance = np.abs(sv).mean(axis=0)
        df_imp = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": importance,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df_imp.insert(0, "rank", df_imp.index + 1)
        df_imp.to_csv(SHAP_DIR / f"jet{jet_idx}_{model_name}_importance.csv", index=False)

        # Bar plot global (top 20)
        top20 = df_imp.head(20).iloc[::-1]
        plt.figure(figsize=(8, max(4, 0.3 * len(top20))))
        plt.barh(top20["feature"], top20["mean_abs_shap"])
        plt.xlabel("mean(|SHAP value|)")
        plt.title(f"SHAP global — jet {jet_idx} — {model_name}")
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"jet{jet_idx}_{model_name}_importance.png", dpi=120)
        plt.close()

        # Beeswarm — distribución por feature
        try:
            plt.figure()
            shap.summary_plot(sv, X_sample, feature_names=feature_names,
                              show=False, max_display=20)
            plt.tight_layout()
            plt.savefig(SHAP_DIR / f"jet{jet_idx}_{model_name}_beeswarm.png",
                        dpi=120, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"    beeswarm falló: {exc}", flush=True)

        # SHAP por predicción individual: 4 casos representativos.
        proba_sample = model.predict_proba(X_sample)[:, 1]
        casos = {
            "top_signal": int(np.argmax(proba_sample)),
            "top_background": int(np.argmin(proba_sample)),
        }
        # worst_FP: predicho como s con alta proba pero la verdad es b
        fp_mask = (y_sample == 0)
        if fp_mask.any():
            casos["worst_FP"] = int(np.where(fp_mask)[0][np.argmax(proba_sample[fp_mask])])
        fn_mask = (y_sample == 1)
        if fn_mask.any():
            casos["worst_FN"] = int(np.where(fn_mask)[0][np.argmin(proba_sample[fn_mask])])

        for nombre, i in casos.items():
            try:
                plt.figure()
                shap.plots.waterfall(
                    shap.Explanation(
                        values=sv[i],
                        base_values=base_value,
                        data=X_sample[i],
                        feature_names=feature_names,
                    ),
                    max_display=15,
                    show=False,
                )
                plt.title(f"jet {jet_idx} | {nombre} | proba={proba_sample[i]:.3f} | y={y_sample[i]}")
                plt.tight_layout()
                plt.savefig(
                    SHAP_DIR / f"jet{jet_idx}_{model_name}_waterfall_{nombre}.png",
                    dpi=120, bbox_inches="tight",
                )
                plt.close()
            except Exception as exc:
                print(f"    waterfall {nombre} falló: {exc}", flush=True)

        print(f"    SHAP guardado en {SHAP_DIR}", flush=True)
    except Exception as exc:
        print(f"    [shap] error: {exc}", flush=True)


# ============================================================
# Pipeline principal por jet
# ============================================================
def run_jet(jet_idx, dev, hold):
    """dev/hold = dicts con keys 'X', 'y' (Series), 'w' (np.array)."""
    print(f"\n=== jet={jet_idx} | dev={len(dev['X'])} | hold={len(hold['X'])} ===", flush=True)

    # Detectar drops solo con el subset DEV (no leakage del holdout).
    groups = detectar_drops_y_groups(dev["X"])
    X_dev_clean = groups["X_clean"]
    X_hold_clean = hold["X"].drop(columns=groups["drops_estructurales"])

    y_dev = dev["y"].to_numpy() if hasattr(dev["y"], "to_numpy") else np.asarray(dev["y"])
    y_hold = hold["y"].to_numpy() if hasattr(hold["y"], "to_numpy") else np.asarray(hold["y"])
    w_dev = np.asarray(dev["w"], dtype=float)
    w_hold = np.asarray(hold["w"], dtype=float)

    folds = get_stratified_folds(y_dev, n_splits=CV_SPLITS, random_state=RAND_STATE)

    feat_eff = len(groups["log1p_cols"]) + len(groups["standard_cols"]) + (
        1 if "DER_mass_MMC" in X_dev_clean.columns else 0
    )

    filas = []
    pipelines_por_modelo = {}
    proba_oof_por_modelo = {}
    proba_hold_por_modelo = {}    # para el ensemble global
    train_strategy_por_modelo = {}

    for model_name, estimator, model_grid, needs_scaling in get_models_grids(y_dev):
        print(f"\n  -> {model_name}  (scaling={'yes' if needs_scaling else 'no'})", flush=True)
        preproc = build_preprocessor_jet(groups, scalers=needs_scaling)
        pipe = Pipeline([("preprocessor", preproc), ("model", clone(estimator))])
        param_dist = {**model_grid, **param_grid_pipe_no_scale}

        # 1. Búsqueda con return_train_score=True para diagnosticar overfit.
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            scoring=SCORER,
            refit=True,
            cv=folds,
            n_iter=N_ITER,
            n_jobs=SEARCH_N_JOBS,
            random_state=RAND_STATE,
            verbose=1,
            error_score=np.nan,
            return_train_score=True,
        )
        t0 = perf_counter()
        search.fit(X_dev_clean, y_dev)
        elapsed_search = perf_counter() - t0

        best_idx = search.best_index_
        cvres = search.cv_results_
        mean_val = float(cvres["mean_test_score"][best_idx])
        std_val = float(cvres["std_test_score"][best_idx])
        mean_train = float(cvres.get("mean_train_score", [np.nan] * len(cvres["mean_test_score"]))[best_idx])
        train_val_gap = mean_train - mean_val if not np.isnan(mean_train) else float("nan")

        model_p, pipe_p = split_params(search.best_params_)
        best_pipe = search.best_estimator_

        # 2. AMS-OOF en dos variantes: sin pesos vs con pesos.
        # Para MLP, "con pesos" es weight-sampling (no acepta sample_weight);
        # para los demás, sample_weight clásico vía fit_params.
        weight_variant = "weight_sampled" if model_name == "mlp" else "sample_weight"

        print(f"    OOF sin pesos...", flush=True)
        t0 = perf_counter()
        proba_no_w = cv_oof_proba(best_pipe, X_dev_clean, y_dev, w_dev, folds, weight_strategy="none")
        ams_opt_now, thr_now, _ = buscar_threshold_y_ams(y_dev, proba_no_w, w_dev)
        t_no_w = perf_counter() - t0

        print(f"    OOF con pesos ({weight_variant})...", flush=True)
        t0 = perf_counter()
        try:
            proba_w = cv_oof_proba(
                best_pipe, X_dev_clean, y_dev, w_dev, folds,
                weight_strategy=weight_variant,
            )
            ams_opt_w, thr_w, _ = buscar_threshold_y_ams(y_dev, proba_w, w_dev)
        except Exception as exc:
            print(f"    {weight_variant} falló: {exc}", flush=True)
            proba_w = proba_no_w
            ams_opt_w, thr_w = float("nan"), float("nan")
        t_w = perf_counter() - t0

        # 3. Quedarse con la variante de mejor AMS_OOF.
        if not np.isnan(ams_opt_w) and ams_opt_w > ams_opt_now:
            best_proba, ams_best, thr_best, train_strategy = proba_w, ams_opt_w, thr_w, weight_variant
        else:
            best_proba, ams_best, thr_best, train_strategy = proba_no_w, ams_opt_now, thr_now, "no_weight"

        # 4. Métricas OOF al threshold óptimo.
        oof_metrics = metrics_at_threshold(y_dev, best_proba, w_dev, thr_best)

        # 5. Holdout: refit best_pipe sobre dev completo con la strategy ganadora,
        #    predict en hold, métricas al threshold OOF (sin re-tunear en hold).
        pipe_dev_full = fit_full(
            best_pipe, X_dev_clean, y_dev, w_dev,
            weight_strategy=train_strategy,
        )
        holdout_metrics, proba_hold_indiv = evaluate_holdout(
            pipe_dev_full, X_hold_clean, y_hold, w_hold, thr_best
        )

        proba_oof_por_modelo[model_name] = best_proba
        proba_hold_por_modelo[model_name] = (proba_hold_indiv, thr_best)
        pipelines_por_modelo[model_name] = best_pipe
        train_strategy_por_modelo[model_name] = train_strategy

        save_path = MODELS_DIR / f"jet{jet_idx}_{model_name}.joblib"
        joblib.dump(pipe_dev_full, save_path)

        filas.append({
            "jet": jet_idx,
            "model": model_name,
            "mean_ap_val": mean_val,
            "std_ap_val": std_val,
            "mean_ap_train": mean_train,
            "train_val_gap": train_val_gap,
            "ams_no_w_optimal": ams_opt_now,
            "thr_no_w": thr_now,
            "ams_w_optimal": ams_opt_w,
            "thr_w": thr_w,
            "ams_best": ams_best,
            "best_threshold": thr_best,
            "train_strategy": train_strategy,
            **{f"oof_{k}": v for k, v in oof_metrics.items()},
            **holdout_metrics,
            "search_seconds": round(elapsed_search, 1),
            "oof_no_w_seconds": round(t_no_w, 1),
            "oof_w_seconds": round(t_w, 1),
            "n_dev": len(X_dev_clean),
            "n_hold": len(X_hold_clean),
            "n_features_eff": feat_eff,
            "drops_estructurales": ", ".join(groups["drops_estructurales"]) or "—",
            "model_params": params_to_str(model_p),
            "preprocessor_params": params_to_str(pipe_p),
            "saved_path": str(save_path),
        })

        del search
        gc.collect()

    df_models = pd.DataFrame(filas).sort_values("ams_best", ascending=False).reset_index(drop=True)
    df_models.insert(0, "rank", df_models.index + 1)
    df_models.to_csv(OUTPUT_DIR / f"tabla_jet_{jet_idx}.csv", index=False)
    print(f"\n[jet {jet_idx}] tabla individual guardada", flush=True)

    # 6. Soft voting + Stacking
    voting_rows, voting_holdout = run_voting_ensemble(
        jet_idx, df_models, proba_oof_por_modelo, y_dev, w_dev,
        pipelines_por_modelo, train_strategy_por_modelo,
        X_dev_clean, X_hold_clean, y_hold, w_hold,
    )
    stacking_row, stacking_proba_hold, stacking_thr = run_stacking_ensemble(
        jet_idx, df_models, proba_oof_por_modelo, y_dev, w_dev,
        pipelines_por_modelo, train_strategy_por_modelo,
        X_dev_clean, X_hold_clean, y_hold, w_hold, folds,
    )
    df_ensembles = pd.DataFrame(voting_rows + [stacking_row])
    df_ensembles.to_csv(OUTPUT_DIR / f"tabla_jet_{jet_idx}_ensembles.csv", index=False)

    # 7. Refit sobre TODO el training (dev+hold) → modelo para submission.
    best_row = df_models.iloc[0]
    best_name = best_row["model"]
    best_thr = float(best_row["best_threshold"])
    best_strategy = best_row["train_strategy"]

    X_full = pd.concat([X_dev_clean, X_hold_clean])
    y_full = np.concatenate([y_dev, y_hold])
    w_full = np.concatenate([w_dev, w_hold])

    pipe_full = fit_full(
        pipelines_por_modelo[best_name], X_full, y_full, w_full,
        weight_strategy=best_strategy,
    )
    full_path = MODELS_DIR / f"jet{jet_idx}_{best_name}_full.joblib"
    joblib.dump(pipe_full, full_path)

    # 8. SHAP del best individual sobre el modelo refit en todo el training.
    tree_compatible = {"random_forest", "gradient_boosting", "xgboost", "decision_tree"}
    if HAS_SHAP and best_name in tree_compatible:
        run_shap_for_best(jet_idx, best_name, pipe_full, X_full, y_full, w_full)
    else:
        print(f"  [shap] saltado (HAS_SHAP={HAS_SHAP}, model={best_name})", flush=True)

    # 9. Config para submit.py
    submission_entry = {
        "model_name": best_name,
        "threshold": best_thr,
        "train_strategy": best_strategy,
        "joblib_path": str(full_path.relative_to(SCRIPT_DIR)).replace("\\", "/"),
        "drops_estructurales": groups["drops_estructurales"],
        "expected_columns": list(X_dev_clean.columns),
        "holdout_ams": float(best_row.get("holdout_ams", float("nan"))),
        "oof_ams": float(best_row["ams_best"]),
    }

    # 10. Probas de holdout por esquema, para evaluación global del ensemble.
    indiv_proba, indiv_thr = proba_hold_por_modelo[best_name]
    schemes_holdout = {"individual_best": (indiv_proba, indiv_thr)}
    schemes_holdout.update(voting_holdout)
    schemes_holdout["stacking_meta_lr"] = (stacking_proba_hold, stacking_thr)

    jet_holdout = {
        "y": y_hold,
        "w": w_hold,
        "schemes": schemes_holdout,  # scheme -> (proba_hold, thr_jet)
    }

    return df_models, df_ensembles, submission_entry, jet_holdout


# ============================================================
# Ensemble GLOBAL: AMS sobre el holdout completo (4 jets juntos)
# ============================================================
def evaluate_global_ensemble(jet_holdout_data):
    """Concatena las probas de holdout de cada jet en un único vector y
    calcula AMS sobre el holdout completo, en dos variantes:
        - threshold por jet: cada bloque usa el threshold óptimo de su jet.
        - threshold global: barrido optimizando AMS sobre el vector global.
    Una fila por esquema (individual_best, voting_*, stacking_meta_lr)."""
    schemes = list(jet_holdout_data[0]["schemes"].keys())

    # y_full y w_full son comunes a todos los esquemas (no dependen del modelo).
    y_full = np.concatenate([jet_holdout_data[j]["y"] for j in (0, 1, 2, 3)])
    w_full = np.concatenate([jet_holdout_data[j]["w"] for j in (0, 1, 2, 3)])

    rows = []
    for scheme in schemes:
        proba_full = np.concatenate(
            [jet_holdout_data[j]["schemes"][scheme][0] for j in (0, 1, 2, 3)]
        )
        thr_per_jet = {
            j: float(jet_holdout_data[j]["schemes"][scheme][1]) for j in (0, 1, 2, 3)
        }

        # Variante A: threshold por jet (cada bloque con el suyo).
        y_pred_per_jet = np.concatenate([
            (jet_holdout_data[j]["schemes"][scheme][0]
             >= jet_holdout_data[j]["schemes"][scheme][1]).astype(int)
            for j in (0, 1, 2, 3)
        ])
        try:
            ams_per_jet_thr = float(ams_score(y_full, y_pred_per_jet, weights=w_full))
        except ValueError:
            ams_per_jet_thr = float("nan")

        # Variante B: un único threshold global óptimo.
        ams_global_opt, thr_global, ams_05_global = buscar_threshold_y_ams(
            y_full, proba_full, w_full
        )
        m_global = metrics_at_threshold(y_full, proba_full, w_full, thr_global)

        rows.append({
            "scheme": scheme,
            "n_holdout": len(y_full),
            "ams_per_jet_thresholds": ams_per_jet_thr,
            "thresholds_per_jet": json.dumps(thr_per_jet),
            "ams_global_at_05": ams_05_global,
            "ams_global_optimal": ams_global_opt,
            "best_global_threshold": thr_global,
            **{f"global_{k}": v for k, v in m_global.items()},
        })

    df = pd.DataFrame(rows).sort_values(
        "ams_per_jet_thresholds", ascending=False
    ).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


# ============================================================
# Main
# ============================================================
def main():
    print(f"CPUs disponibles: {os.cpu_count()}")
    print(f"SEARCH_N_JOBS={SEARCH_N_JOBS} | N_ITER={N_ITER} | CV_SPLITS={CV_SPLITS}")
    print(f"HOLDOUT_SIZE={HOLDOUT_SIZE} | TOP_K_FOR_VOTING={TOP_K_FOR_VOTING}")
    print(f"métrica de selección: average_precision; AMS para ranking final")
    print(f"resultados en: {OUTPUT_DIR}")

    X, Y, weights = cargar_datos()

    # Split global dev/holdout estratificado.
    parts = split_dev_holdout(X, Y, weights)
    print(f"[split] dev={len(parts['X_dev'])} | hold={len(parts['X_hold'])}")

    # Particionado por jet sobre dev y holdout por separado.
    splits_dev = split_by_jet(parts["X_dev"], parts["y_dev"], parts["w_dev"])
    splits_hold = split_by_jet(parts["X_hold"], parts["y_hold"], parts["w_hold"])

    df_all_models, df_all_ensembles = [], []
    submission_config = {}
    jet_holdout_data = {}
    for jet in (0, 1, 2, 3):
        df_m, df_e, sub_entry, jet_hold = run_jet(
            jet, splits_dev[jet], splits_hold[jet]
        )
        df_all_models.append(df_m)
        df_all_ensembles.append(df_e)
        submission_config[str(jet)] = sub_entry
        jet_holdout_data[jet] = jet_hold

    pd.concat(df_all_models, ignore_index=True).to_csv(
        OUTPUT_DIR / "tabla_modelos_all.csv", index=False
    )
    pd.concat(df_all_ensembles, ignore_index=True).to_csv(
        OUTPUT_DIR / "tabla_ensembles_all.csv", index=False
    )

    # AMS GLOBAL del clasificador ensamblado (rutea por jet sobre el holdout).
    print("\n" + "=" * 70)
    print("Evaluación global del ensemble por jet (holdout completo):")
    print("=" * 70)
    df_global = evaluate_global_ensemble(jet_holdout_data)
    df_global.to_csv(OUTPUT_DIR / "ams_global.csv", index=False)
    print(df_global[[
        "rank", "scheme", "ams_per_jet_thresholds",
        "ams_global_optimal", "best_global_threshold",
        "global_roc_auc", "global_f1",
    ]].to_string(index=False))

    # Config para submit.py
    SUBMIT_CONFIG_PATH.write_text(json.dumps(submission_config, indent=2, ensure_ascii=False))
    print(f"\n[submit] config persistido en {SUBMIT_CONFIG_PATH}")

    print("\n" + "=" * 70)
    print("Resumen de salidas:")
    for jet in (0, 1, 2, 3):
        print(f"  jet {jet}: tabla_jet_{jet}.csv + tabla_jet_{jet}_ensembles.csv")
    print(f"  consolidados: tabla_modelos_all.csv, tabla_ensembles_all.csv")
    print(f"  ams global ensamblado: {OUTPUT_DIR / 'ams_global.csv'}")
    print(f"  config submission: {SUBMIT_CONFIG_PATH}")
    if HAS_SHAP:
        print(f"  shap: {SHAP_DIR}")
    print(f"  modelos (dev y full): {MODELS_DIR}")


if __name__ == "__main__":
    main()
