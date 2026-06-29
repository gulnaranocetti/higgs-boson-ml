"""
Versión arreglada de notebooks/guille_data_exploration.ipynb.

Fixes aplicados (ver mensaje de Claude para detalles):
  1. n_jobs=1 dentro de los estimadores (evita anidar paralelismo).
  2. n_estimators de RandomForest capado en 400.
  3. Scorer único explícito vía get_scorer (evita el ValueError de
     "multi-metric scoring" que aparecía con scoring="average_precision").
  4. Un único nivel de paralelismo controlado por SEARCH_N_JOBS.
  5. SVC removido del set de modelos (intratable con ~100k filas).
  6. Estructura de script con __main__ para que se corra desde terminal,
     no desde el kernel del notebook.
"""

import gc
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform

from sklearn.base import BaseEstimator, ClassifierMixin, clone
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


# ============================================================
# Config
# ============================================================
RAND_STATE = 42

# (FIX 4) Un único nivel de paralelismo. -1 = todos los cores.
# Si la máquina queda inutilizable mientras corre, bajalo a 4 u 8.
SEARCH_N_JOBS = -1

N_ITER = 15
CV_SPLITS = 5

# (FIX 3) Scorer como callable -> sklearn usa el camino single-metric y
# no dispara el "ValueError: For multi-metric scoring, refit must be...".
SCORER = get_scorer("average_precision")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "training.csv"
OUTPUT_DIR = SCRIPT_DIR / "resultados_busqueda"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# Carga y separación por PRI_jet_num
# ============================================================
data_train = pd.read_csv(DATA_PATH, index_col="EventId")
X_train = data_train.drop(["Weight", "Label"], axis=1)
y_train = (data_train["Label"] == "s").astype(int)

X_train_0 = X_train[X_train["PRI_jet_num"] == 0]
X_train_1 = X_train[X_train["PRI_jet_num"] == 1]
X_train_2 = X_train[X_train["PRI_jet_num"] == 2]
X_train_3 = X_train[X_train["PRI_jet_num"] == 3]

y_train_0 = y_train.loc[X_train_0.index]
y_train_1 = y_train.loc[X_train_1.index]
y_train_2 = y_train.loc[X_train_2.index]
y_train_3 = y_train.loc[X_train_3.index]

cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RAND_STATE)

train_sep = {
    0: {"X": X_train_0, "y": y_train_0, "cv": cv},
    1: {"X": X_train_1, "y": y_train_1, "cv": cv},
    2: {"X": X_train_2, "y": y_train_2, "cv": cv},
    3: {"X": X_train_3, "y": y_train_3, "cv": cv},
}


# ============================================================
# Detección de columnas estructuralmente faltantes (-999)
# ============================================================
def get_proportions(X, y, index):
    prop_pos = (y == 1).mean()
    cant = len(X)
    faltantes = {}
    for col in X.columns:
        if -999 in X[col].unique():
            if (X[col] == -999).all():
                faltantes[col] = "FALTAN_todos"
            else:
                faltantes[col] = (X[col] == -999).mean()
        else:
            faltantes[col] = "ESTAN_todos"
    return {"cant_jets": index, "prop": prop_pos, "cant_instancias": cant, **faltantes}


props_rows = [get_proportions(d["X"], d["y"], i) for i, d in train_sep.items()]
props_df = pd.DataFrame(props_rows)

cols_to_drop = {
    i: [c for c in X_train.columns if props_df.iloc[i][c] == "FALTAN_todos"]
    for i in range(4)
}

X_train_00 = X_train_0.drop(columns=cols_to_drop[0])
X_train_11 = X_train_1.drop(columns=cols_to_drop[1])
X_train_22 = X_train_2.drop(columns=cols_to_drop[2])
X_train_33 = X_train_3.drop(columns=cols_to_drop[3])


# ============================================================
# Sugerencia de preprocesamiento por columna
# ============================================================
def suggest_preprocessing_columns(
    X,
    low_variance_threshold=1e-8,
    skew_threshold=1.0,
    outlier_ratio_threshold=0.10,
    zero_dominance_threshold=0.98,
    max_unique_binary=2,
):
    X_num = X.select_dtypes(include=[np.number]).copy()
    drop_cols, log1p_cols, standard_cols = [], [], []

    for col in X_num.columns:
        s = X_num[col].dropna()
        if len(s) == 0:
            drop_cols.append(col)
            continue

        n_unique = s.nunique()
        unique_values = set(s.unique())
        is_binary = n_unique <= max_unique_binary and unique_values.issubset({0, 1})

        var_val = s.var()
        skew_val = s.skew()
        zero_ratio = (s == 0).mean()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outlier_ratio = (
            ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() if iqr > 0 else 0.0
        )

        if n_unique <= 1 or var_val <= low_variance_threshold:
            drop_cols.append(col)
        elif zero_ratio >= zero_dominance_threshold:
            drop_cols.append(col)
        elif (
            s.min() >= 0
            and not is_binary
            and (skew_val > skew_threshold or outlier_ratio > outlier_ratio_threshold)
        ):
            log1p_cols.append(col)
        else:
            standard_cols.append(col)

    return {"drop_cols": drop_cols, "log1p_cols": log1p_cols, "standard_cols": standard_cols}


column_groups = {
    0: suggest_preprocessing_columns(X_train_00),
    1: suggest_preprocessing_columns(X_train_11),
    2: suggest_preprocessing_columns(X_train_22),
    3: suggest_preprocessing_columns(X_train_33),
}


# ============================================================
# Pipelines de preprocesamiento
# ============================================================
def build_preprocessor(column_groups, scalers=True):
    drop_cols = column_groups.get("drop_cols", [])
    log1p_cols = column_groups.get("log1p_cols", [])
    standard_cols = column_groups.get("standard_cols", [])

    skewed_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("transformer", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])

    standard_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])

    impute_mass_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", missing_values=-999)),
        ("scaler", StandardScaler() if scalers else "passthrough"),
    ])

    return ColumnTransformer(
        transformers=[
            ("drop", "drop", drop_cols),
            ("nan", impute_mass_pipeline, ["DER_mass_MMC"]),
            ("skewed", skewed_pipeline, log1p_cols),
            ("standard", standard_pipeline, standard_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(column_groups, estimator, scalers=True):
    return Pipeline([
        ("preprocessor", build_preprocessor(column_groups, scalers)),
        ("model", estimator),
    ])


# ============================================================
# Grids de hiperparámetros
# ============================================================
log1p_transformer = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
sqrt_transformer = FunctionTransformer(np.sqrt, feature_names_out="one-to-one")


def _identity(x):
    return x


identity_transformer = FunctionTransformer(_identity, feature_names_out="one-to-one")

param_grid_pipe_scale = {
    "preprocessor__skewed__transformer": [log1p_transformer, sqrt_transformer, identity_transformer],
    "preprocessor__standard__scaler": [StandardScaler(), RobustScaler()],
    "preprocessor__skewed__scaler": [StandardScaler(), RobustScaler()],
    "preprocessor__skewed__imputer": [SimpleImputer(missing_values=-999, strategy="median")],
}
param_grid_pipe_no_scale = {
    "preprocessor__skewed__transformer": [log1p_transformer, sqrt_transformer, identity_transformer],
    "preprocessor__skewed__imputer": [SimpleImputer(missing_values=-999, strategy="median")],
}


class ModelParam:
    def __init__(self, param_grid, estimator):
        self.param_grid = param_grid
        self.estimator = estimator


decision_tree_param_grid = {
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": randint(2, 31),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__ccp_alpha": loguniform(1e-5, 1e-1),
}

gradient_boosting_param_grid = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 3e-1),
    "model__max_depth": randint(2, 8),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__subsample": uniform(0.5, 0.5),
    "model__max_features": [None, "sqrt", "log2"],
}

# (FIX 2) tope de 400 árboles (antes 800).
random_forest_param_grid = {
    "model__n_estimators": randint(100, 401),
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__max_depth": [None] + list(range(3, 31)),
    "model__min_samples_split": randint(2, 21),
    "model__min_samples_leaf": randint(1, 21),
    "model__max_features": [None, "sqrt", "log2"],
    "model__bootstrap": [True, False],
    "model__ccp_alpha": loguniform(1e-5, 1e-2),
}

xgboost_param_grid = {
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

adaboost_param_grid = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 1.0),
}

# (FIX 1) n_jobs=1 en cada estimador. El paralelismo lo hace el search.
model_and_params_trees = [
    ModelParam(decision_tree_param_grid, DecisionTreeClassifier(random_state=RAND_STATE)),
    ModelParam(gradient_boosting_param_grid, GradientBoostingClassifier(random_state=RAND_STATE)),
    ModelParam(random_forest_param_grid, RandomForestClassifier(random_state=RAND_STATE, n_jobs=1)),
    ModelParam(xgboost_param_grid, XGBClassifier(random_state=RAND_STATE, eval_metric="logloss", n_jobs=1)),
    ModelParam(adaboost_param_grid, AdaBoostClassifier(random_state=RAND_STATE)),
]

logreg_param_grid = {
    "model__C": loguniform(1e-4, 1e2),
    "model__penalty": ["l1", "l2"],
    "model__solver": ["liblinear", "saga"],
    "model__class_weight": [None, "balanced"],
    "model__max_iter": randint(200, 2001),
}

# (FIX 5) SVC removido: con ~100k filas no termina y satura RAM. Si querés
# probarlo, hacelo aparte sobre una submuestra de 10-20k.
model_and_params_no_trees = [
    ModelParam(logreg_param_grid, LogisticRegression(random_state=RAND_STATE, n_jobs=1)),
]


# ============================================================
# Búsqueda
# ============================================================
def try_all_for_ds(index, model_and_params_tree, models_and_params_no_tree):
    best_result = None
    column_group = column_groups[index]
    X = train_sep[index]["X"]
    y = train_sep[index]["y"]

    print(f"\n=== Dataset {index} | filas={len(X)} ===", flush=True)
    print("Fitting tree based models", flush=True)

    for tree_model in model_and_params_tree:
        model_name = tree_model.estimator.__class__.__name__
        print(f"  -> {model_name}", flush=True)

        pipeline_tree = build_model_pipeline(column_group, tree_model.estimator, scalers=False)
        param_grid = {**tree_model.param_grid, **param_grid_pipe_no_scale}

        search = RandomizedSearchCV(
            estimator=pipeline_tree,
            param_distributions=param_grid,
            scoring=SCORER,
            refit=True,
            cv=train_sep[index]["cv"],
            n_jobs=SEARCH_N_JOBS,
            verbose=1,
            n_iter=N_ITER,
            return_train_score=False,
        )
        search.fit(X, y)

        if best_result is None or search.best_score_ > best_result["best_score"]:
            best_result = {
                "model_type": "tree_based",
                "model_name": model_name,
                "best_score": float(search.best_score_),
                "best_params": search.best_params_,
            }

        joblib.dump(best_result, OUTPUT_DIR / f"best_result_ds_{index}_{model_name}.joblib")
        del search, pipeline_tree
        gc.collect()

    print("Fitting NON tree based models", flush=True)

    for nt_model in models_and_params_no_tree:
        model_name = nt_model.estimator.__class__.__name__
        print(f"  -> {model_name}", flush=True)

        pipeline_no_tree = build_model_pipeline(column_group, nt_model.estimator, scalers=True)
        param_grid = {**nt_model.param_grid, **param_grid_pipe_scale}

        search = RandomizedSearchCV(
            estimator=pipeline_no_tree,
            param_distributions=param_grid,
            scoring=SCORER,
            refit=True,
            cv=train_sep[index]["cv"],
            n_jobs=SEARCH_N_JOBS,
            verbose=1,
            n_iter=N_ITER,
            return_train_score=False,
        )
        search.fit(X, y)

        if best_result is None or search.best_score_ > best_result["best_score"]:
            best_result = {
                "model_type": "no_tree_based",
                "model_name": model_name,
                "best_score": float(search.best_score_),
                "best_params": search.best_params_,
            }

        joblib.dump(best_result, OUTPUT_DIR / f"best_result_ds_{index}_{model_name}.joblib")
        del search, pipeline_no_tree
        gc.collect()

    return best_result


# ============================================================
# Clasificador combinado por jets
# ============================================================
class JetSplitClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, pipelines_by_jet, jet_col="PRI_jet_num"):
        self.pipelines_by_jet = pipelines_by_jet
        self.jet_col = jet_col

    def fit(self, X, y):
        self.fitted_pipelines_ = {}
        for jet_num, pipeline in self.pipelines_by_jet.items():
            mask = X[self.jet_col] >= 3 if jet_num == 3 else X[self.jet_col] == jet_num
            X_j = X.loc[mask].copy()
            y_j = y.loc[mask].copy()
            pipe = clone(pipeline)
            pipe.fit(X_j, y_j)
            self.fitted_pipelines_[jet_num] = pipe
        return self

    def predict_proba(self, X):
        proba = np.zeros((len(X), 2))
        for jet_num, pipe in self.fitted_pipelines_.items():
            mask = X[self.jet_col] >= 3 if jet_num == 3 else X[self.jet_col] == jet_num
            if mask.sum() == 0:
                continue
            proba[mask, :] = pipe.predict_proba(X.loc[mask])
        return proba

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print(f"CPUs disponibles: {os.cpu_count()}")
    print(f"SEARCH_N_JOBS = {SEARCH_N_JOBS}")
    print(f"N_ITER = {N_ITER} | CV_SPLITS = {CV_SPLITS}")

    for ds_index in [0, 1, 2, 3]:
        best = try_all_for_ds(ds_index, model_and_params_trees, model_and_params_no_trees)
        joblib.dump(best, SCRIPT_DIR / f"best_result_{ds_index}.joblib")
        print(f"Mejor para dataset {ds_index}: {best}", flush=True)
