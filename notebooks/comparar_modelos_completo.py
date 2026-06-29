"""
Comparación combinada:
  Parte A — datasets separados por PRI_jet_num (de guille_data_exploration_fixed.py)
  Parte B — dataset completo con varios pipelines de preprocesamiento (de comparar_modelos.py)

Métrica unificada: average_precision (PR-AUC), reemplaza ROC AUC del original.

Salida: 5 tablas (4 una por jet + 1 dataset completo) en CSV y stdout, con
hiperparámetros del mejor modelo por fila. Ranking y métricas auxiliares incluidas.

Uso:
    python notebooks/comparar_modelos_completo.py
    # con log:
    python notebooks/comparar_modelos_completo.py *> notebooks/comparacion.log
"""

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from time import perf_counter

# ------------------------------------------------------------
# sys.path para que importen utils y data_preprocessing
# ------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (REPO_ROOT, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Silenciar deprecations ruidosas de sklearn 1.8 / log1p sobre -999.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*log1p.*")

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils import ams_score, get_stratified_folds
from data_preprocessing import (
    gradient_boosting_param_grid as dp_gb_grid,
    logreg_param_grid as dp_logreg_grid,
    pipe_3,
    pipe_3_param_grid,
    pipe_4,
    pipe_4_param_grid,
    pipe_6,
    pipe_6_param_grid,
    preprocessor_full,
    random_forest_param_grid as dp_rf_grid,
    xgboost_param_grid as dp_xgb_grid,
)


# ============================================================
# Config
# ============================================================
RAND_STATE = 42
N_ITER = 15
CV_SPLITS = 5
SEARCH_N_JOBS = -1            # un único nivel de paralelismo (estimadores quedan en n_jobs=1)
SCORER = get_scorer("average_precision")
SCORING_NAME = "average_precision"

# None = usar todo el dataset. Para una primera prueba rápida poner ej. 50000.
SUBSAMPLE_FULL = None

DATA_PATH = REPO_ROOT / "data" / "training.csv"
OUTPUT_DIR = SCRIPT_DIR / "resultados_comparacion"
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = OUTPUT_DIR / "modelos"
MODELS_DIR.mkdir(exist_ok=True)


# ============================================================
# Helpers de presentación de hiperparámetros
# ============================================================
def _stringify(v):
    """Convierte valores de hiperparámetros en algo legible para tabla."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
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
    """Separa best_params en (model_params, pipeline_params) ya stringificados."""
    model_p, pipe_p = {}, {}
    for k, v in best_params.items():
        sv = _stringify(v)
        if k.startswith("model__"):
            model_p[k.replace("model__", "", 1)] = sv
        else:
            pipe_p[k] = sv
    return model_p, pipe_p


def params_to_str(d):
    """Compacto, ordenado, para columna CSV/print."""
    if not d:
        return ""
    items = sorted(d.items())
    return "; ".join(f"{k}={v}" for k, v in items)


def _select(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


# ============================================================
# Carga de datos
# ============================================================
def cargar_datos():
    print(f"[data] cargando {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, index_col="EventId")
    if SUBSAMPLE_FULL is not None:
        df = df.sample(n=SUBSAMPLE_FULL, random_state=RAND_STATE)
        print(f"[data] SUBSAMPLE_FULL activo: {SUBSAMPLE_FULL} filas")
    Y = (df["Label"] == "s").astype(int)
    weights = df["Weight"].to_numpy(dtype=float)
    X = df.drop(columns=["Label", "Weight"])
    print(f"[data] X={X.shape} | positivos={Y.mean():.3f}")
    return X, Y, weights


# ============================================================
# PARTE A — Datasets separados por PRI_jet_num
# (lógica copiada/condensada de guille_data_exploration_fixed.py)
# ============================================================
def split_by_jet(X, y, weights):
    """Slicea X, y, weights por valor de PRI_jet_num.
    weights es un numpy array alineado posicionalmente con X (no se usa en
    entrenamiento; solo para AMS al evaluar)."""
    splits = {}
    for jet in (0, 1, 2, 3):
        mask = (X["PRI_jet_num"] == jet).to_numpy()
        splits[jet] = {"X": X[mask], "y": y[mask], "w": weights[mask]}
    return splits


def detectar_drops_y_groups(X_jet):
    """Por cada subset por jet: detecta columnas estructuralmente faltantes (-999 en todas las filas)
    y agrupa el resto en drop_cols / log1p_cols / standard_cols."""
    drops_estructurales = []
    for col in X_jet.columns:
        s = X_jet[col]
        if (s == -999).all():
            drops_estructurales.append(col)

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


def build_preprocessor_jet(column_groups, scalers=True):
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


# Grids para parte A
log1p_t = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
sqrt_t = FunctionTransformer(np.sqrt, feature_names_out="one-to-one")


def _identity(x):
    return x


identity_t = FunctionTransformer(_identity, feature_names_out="one-to-one")

param_grid_pipe_scale_jet = {
    "preprocessor__skewed__transformer": [log1p_t, sqrt_t, identity_t],
    "preprocessor__standard__scaler": [StandardScaler(), RobustScaler()],
    "preprocessor__skewed__scaler": [StandardScaler(), RobustScaler()],
    "preprocessor__skewed__imputer": [SimpleImputer(missing_values=-999, strategy="median")],
}
param_grid_pipe_no_scale_jet = {
    "preprocessor__skewed__transformer": [log1p_t, sqrt_t, identity_t],
    "preprocessor__skewed__imputer": [SimpleImputer(missing_values=-999, strategy="median")],
}

decision_tree_grid = {
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": randint(2, 31),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__ccp_alpha": loguniform(1e-5, 1e-1),
}
gb_grid_jet = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 3e-1),
    "model__max_depth": randint(2, 8),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__subsample": uniform(0.5, 0.5),
    "model__max_features": [None, "sqrt", "log2"],
}
rf_grid_jet = {
    "model__n_estimators": randint(100, 401),
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": [None] + list(range(3, 31)),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__bootstrap": [True, False],
    "model__ccp_alpha": loguniform(1e-5, 1e-2),
}
xgb_grid_jet = {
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
logreg_grid_jet = {
    "model__C": loguniform(1e-4, 1e2),
    "model__penalty": ["l1", "l2"],
    "model__solver": ["liblinear", "saga"],
    "model__class_weight": [None, "balanced"],
    "model__max_iter": randint(200, 2001),
}

MODELS_JET_TREE = [
    ("decision_tree", DecisionTreeClassifier(random_state=RAND_STATE), decision_tree_grid),
    ("gradient_boosting", GradientBoostingClassifier(random_state=RAND_STATE), gb_grid_jet),
    ("random_forest", RandomForestClassifier(random_state=RAND_STATE, n_jobs=1), rf_grid_jet),
    ("xgboost", XGBClassifier(random_state=RAND_STATE, eval_metric="logloss", n_jobs=1, tree_method="hist"), xgb_grid_jet),
    ("adaboost", AdaBoostClassifier(random_state=RAND_STATE), ada_grid),
]
MODELS_JET_NO_TREE = [
    ("logreg", LogisticRegression(random_state=RAND_STATE, n_jobs=1), logreg_grid_jet),
]


def buscar_jet(jet_idx, X_jet, y_jet, w_jet):
    """Corre RandomizedSearchCV para todos los modelos sobre el subset de un jet,
    y luego calcula AMS out-of-fold (sin meter weights en el .fit, solo en la métrica)."""
    print(f"\n=== Parte A | jet={jet_idx} | filas={len(X_jet)} ===", flush=True)
    groups = detectar_drops_y_groups(X_jet)
    X_jet_clean = groups["X_clean"]

    # numpy para evaluación posicional (folds + AMS).
    y_jet_arr = y_jet.to_numpy() if hasattr(y_jet, "to_numpy") else np.asarray(y_jet)
    w_jet_arr = np.asarray(w_jet, dtype=float)

    # Folds materializados, compartidos entre el search y el AMS-OOF.
    folds = get_stratified_folds(y_jet_arr, n_splits=CV_SPLITS, random_state=RAND_STATE)

    feat_eff = len(groups["log1p_cols"]) + len(groups["standard_cols"]) + (
        1 if "DER_mass_MMC" in X_jet_clean.columns else 0
    )

    filas = []

    def _run(model_name, estimator, model_grid, scalers):
        preproc = build_preprocessor_jet(groups, scalers=scalers)
        pipe = Pipeline([("preprocessor", preproc), ("model", clone(estimator))])
        pipe_grid = param_grid_pipe_scale_jet if scalers else param_grid_pipe_no_scale_jet
        param_dist = {**model_grid, **pipe_grid}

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
            return_train_score=False,
        )

        print(f"  -> {model_name}", flush=True)
        t0 = perf_counter()
        search.fit(X_jet_clean, y_jet_arr)
        elapsed_search = perf_counter() - t0

        best_idx = search.best_index_
        cvres = search.cv_results_
        std = float(cvres["std_test_score"][best_idx])
        mean_fit = float(cvres["mean_fit_time"][best_idx])

        # AMS OOF (entrenamiento sin weights, weights solo para la métrica).
        t0 = perf_counter()
        try:
            ams_opt, best_thr, ams_05 = evaluar_ams_oof(
                search.best_estimator_, X_jet_clean, y_jet_arr, w_jet_arr, folds
            )
        except Exception as exc:
            print(f"    FALLO el cálculo de AMS: {exc}", flush=True)
            ams_opt, best_thr, ams_05 = float("nan"), float("nan"), float("nan")
        elapsed_ams = perf_counter() - t0

        model_p, pipe_p = split_params(search.best_params_)

        save_path = MODELS_DIR / f"jet{jet_idx}_{model_name}.joblib"
        joblib.dump(search.best_estimator_, save_path)

        filas.append({
            "jet": jet_idx,
            "model": model_name,
            "mean_ap": float(search.best_score_),
            "std_ap": std,
            "ams_default_05": ams_05,
            "ams_oof_optimal": ams_opt,
            "best_threshold": best_thr,
            "mean_fit_time_s": round(mean_fit, 2),
            "search_seconds": round(elapsed_search, 1),
            "ams_seconds": round(elapsed_ams, 1),
            "n_iter": N_ITER,
            "cv_splits": CV_SPLITS,
            "n_train": len(X_jet_clean),
            "n_features_eff": feat_eff,
            "drops_estructurales": ", ".join(groups["drops_estructurales"]) or "—",
            "log1p_cols": ", ".join(groups["log1p_cols"]) or "—",
            "standard_cols": ", ".join(groups["standard_cols"]) or "—",
            "model_params": params_to_str(model_p),
            "preprocessor_params": params_to_str(pipe_p),
            "saved_path": str(save_path),
        })

        del search, pipe
        gc.collect()

    for name, est, grid in MODELS_JET_TREE:
        _run(name, est, grid, scalers=False)
    for name, est, grid in MODELS_JET_NO_TREE:
        _run(name, est, grid, scalers=True)

    df = pd.DataFrame(filas).sort_values("mean_ap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    csv_path = OUTPUT_DIR / f"tabla_jet_{jet_idx}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[parte A | jet {jet_idx}] tabla guardada en {csv_path}")
    return df


# ============================================================
# PARTE B — Dataset completo (pipelines × modelos)
# (lógica copiada de comparar_modelos.py, métrica cambiada a AP)
# ============================================================
PIPELINES_FULL = [
    ("preprocessor_full", preprocessor_full, {}),
    ("pipe_simple", pipe_4, pipe_4_param_grid),
    ("pipe_log_drop_corr", pipe_3, pipe_3_param_grid),
    ("pipe_power", pipe_6, pipe_6_param_grid),
]

MODELS_FULL = [
    ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RAND_STATE, n_jobs=1), dp_logreg_grid),
    ("random_forest", RandomForestClassifier(random_state=RAND_STATE, n_jobs=1), dp_rf_grid),
    ("gradient_boosting", GradientBoostingClassifier(random_state=RAND_STATE), dp_gb_grid),
    ("xgboost", XGBClassifier(random_state=RAND_STATE, eval_metric="logloss", n_jobs=1, tree_method="hist"), dp_xgb_grid),
]


def evaluar_ams_oof(best_estimator, X, Y, weights, folds, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 50)

    Y_proba_oof = np.empty(len(Y), dtype=float)
    for fold_i, (train_idx, val_idx) in enumerate(folds, start=1):
        est = clone(best_estimator)
        est.fit(_select(X, train_idx), Y[train_idx])
        Y_proba_oof[val_idx] = est.predict_proba(_select(X, val_idx))[:, 1]
        print(f"    fold {fold_i}/{len(folds)} listo", flush=True)

    best_ams, best_threshold = -np.inf, 0.5
    for t in thresholds:
        Y_pred_t = (Y_proba_oof >= t).astype(int)
        try:
            a = ams_score(Y, Y_pred_t, weights=weights)
        except ValueError:
            continue
        if a > best_ams:
            best_ams = a
            best_threshold = float(t)

    Y_pred_05 = (Y_proba_oof >= 0.5).astype(int)
    try:
        ams_default = ams_score(Y, Y_pred_05, weights=weights)
    except ValueError:
        ams_default = float("nan")
    return float(best_ams), best_threshold, float(ams_default)


def buscar_full(X, Y, weights):
    print("\n=== Parte B | dataset completo ===", flush=True)
    Y_arr = Y.to_numpy() if hasattr(Y, "to_numpy") else np.asarray(Y)
    folds = get_stratified_folds(Y_arr, n_splits=CV_SPLITS, random_state=RAND_STATE)

    filas = []
    total = len(PIPELINES_FULL) * len(MODELS_FULL)
    contador = 0

    for pipe_name, pipe, pipe_grid in PIPELINES_FULL:
        for model_name, model, model_grid in MODELS_FULL:
            contador += 1
            tag = f"{pipe_name}__{model_name}"
            print(f"  [{contador}/{total}] {tag}", flush=True)

            estimator = Pipeline([("preprocessing", pipe), ("model", clone(model))])
            param_distributions = {**pipe_grid, **model_grid}

            search = RandomizedSearchCV(
                estimator,
                param_distributions=param_distributions,
                n_iter=N_ITER,
                cv=folds,
                scoring=SCORER,
                n_jobs=SEARCH_N_JOBS,
                refit=True,
                random_state=RAND_STATE,
                verbose=1,
                error_score=np.nan,
                return_train_score=False,
            )

            t0 = perf_counter()
            try:
                search.fit(X, Y_arr)
            except Exception as exc:
                print(f"    FALLO el search: {exc}", flush=True)
                continue
            elapsed_search = perf_counter() - t0

            best = search.best_estimator_

            t0 = perf_counter()
            try:
                ams_opt, best_thr, ams_05 = evaluar_ams_oof(best, X, Y_arr, weights, folds)
            except Exception as exc:
                print(f"    FALLO el cálculo de AMS: {exc}", flush=True)
                ams_opt, best_thr, ams_05 = float("nan"), float("nan"), float("nan")
            elapsed_ams = perf_counter() - t0

            best_idx = search.best_index_
            std = float(search.cv_results_["std_test_score"][best_idx])
            mean_fit = float(search.cv_results_["mean_fit_time"][best_idx])

            saved = MODELS_DIR / f"full_{tag}.joblib"
            joblib.dump(best, saved)

            model_p, pipe_p = split_params(search.best_params_)

            filas.append({
                "pipeline": pipe_name,
                "model": model_name,
                "mean_ap": float(search.best_score_),
                "std_ap": std,
                "ams_default_05": ams_05,
                "ams_oof_optimal": ams_opt,
                "best_threshold": best_thr,
                "mean_fit_time_s": round(mean_fit, 2),
                "search_seconds": round(elapsed_search, 1),
                "ams_seconds": round(elapsed_ams, 1),
                "n_iter": N_ITER,
                "cv_splits": CV_SPLITS,
                "model_params": params_to_str(model_p),
                "preprocessor_params": params_to_str(pipe_p),
                "saved_path": str(saved),
            })

            del search
            gc.collect()

    df = pd.DataFrame(filas).sort_values("mean_ap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    csv_path = OUTPUT_DIR / "tabla_full.csv"
    df.to_csv(csv_path, index=False)
    print(f"[parte B] tabla guardada en {csv_path}")
    return df


# ============================================================
# Print helpers
# ============================================================
def print_tabla(titulo, df, cols_resumen, cols_detalle):
    print("\n" + "=" * 78)
    print(titulo)
    print("=" * 78)
    print("\n-- resumen --")
    print(df[cols_resumen].to_string(index=False))
    print("\n-- hiperparámetros del mejor modelo de cada fila --")
    for _, row in df.iterrows():
        print(f"\n[{row.get('rank', '?')}] {row['model']}"
              + (f" | {row['pipeline']}" if "pipeline" in df.columns else ""))
        print(f"    model_params       : {row['model_params'] or '—'}")
        print(f"    preprocessor_params: {row['preprocessor_params'] or '—'}")


# ============================================================
# Main
# ============================================================
def main():
    print(f"CPUs disponibles: {os.cpu_count()}")
    print(f"SEARCH_N_JOBS={SEARCH_N_JOBS} | N_ITER={N_ITER} | CV_SPLITS={CV_SPLITS}")
    print(f"métrica de comparación: {SCORING_NAME}")
    print(f"resultados en: {OUTPUT_DIR}")

    X, Y, weights = cargar_datos()

    # ---- Parte A: por jet ----
    splits = split_by_jet(X, Y, weights)
    tablas_jet = {}
    for jet in (0, 1, 2, 3):
        tablas_jet[jet] = buscar_jet(
            jet, splits[jet]["X"], splits[jet]["y"], splits[jet]["w"]
        )

    # ---- Parte B: dataset completo ----
    tabla_full = buscar_full(X, Y, weights)

    # ---- Print final ----
    cols_jet_resumen = [
        "rank", "model", "mean_ap", "std_ap",
        "ams_default_05", "ams_oof_optimal", "best_threshold",
        "mean_fit_time_s", "search_seconds", "ams_seconds",
        "n_train", "n_features_eff",
    ]
    for jet in (0, 1, 2, 3):
        print_tabla(
            f"PARTE A — jet={jet}  (drops estructurales: "
            f"{tablas_jet[jet]['drops_estructurales'].iloc[0]})",
            tablas_jet[jet],
            cols_jet_resumen,
            cols_detalle=None,
        )

    cols_full_resumen = [
        "rank", "pipeline", "model", "mean_ap", "std_ap",
        "ams_default_05", "ams_oof_optimal", "best_threshold",
        "mean_fit_time_s", "search_seconds",
    ]
    print_tabla("PARTE B — dataset completo", tabla_full, cols_full_resumen, cols_detalle=None)

    print("\n\nResumen de archivos:")
    for jet in (0, 1, 2, 3):
        print(f"  - {OUTPUT_DIR / f'tabla_jet_{jet}.csv'}")
    print(f"  - {OUTPUT_DIR / 'tabla_full.csv'}")
    print(f"  - modelos en {MODELS_DIR}")


if __name__ == "__main__":
    main()
