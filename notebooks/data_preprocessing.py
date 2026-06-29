import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import uniform
from scipy.stats import randint

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from sklearn.base import BaseEstimator, TransformerMixin
import sys
from pathlib import Path

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint, uniform, loguniform
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier


# Agrega la raiz del repo al sys.path para que el import de utils funcione
# tanto si se corre como script (python notebooks/data_preprocessing.py) como
# si se importa desde un notebook en notebooks/.
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from utils import Modelo, basic_comb_train

# ==============================================================================
# Listas de features por tipo de distribucion
# ==============================================================================

# Heavy-tailed: positivas (>= 0) y muy asimetricas a derecha.
# Masas y momentos transversos. Aplicar log1p antes de escalar.
heavy_tailed_features = [
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_mass_jet_jet",
    "DER_pt_h",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_pt_ratio_lep_tau",
    "PRI_tau_pt",
    "PRI_lep_pt",
    "PRI_met",
    "PRI_met_sumet",
    "PRI_jet_leading_pt",
    "PRI_jet_subleading_pt",
    "PRI_jet_all_pt",
]

# Aproximadamente normales / acotadas: pseudorapidez, deltas y centralities.
# Solo necesitan estandarizacion.
normal_features = [
    "DER_deltaeta_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "DER_met_phi_centrality",
    "DER_lep_eta_centrality",
    "PRI_tau_eta",
    "PRI_lep_eta",
    "PRI_jet_leading_eta",
    "PRI_jet_subleading_eta",
]

# Angulares: distribucion uniforme en [-pi, pi]. Las representamos como
# (sin, cos) para preservar la circularidad (phi=-pi y phi=+pi son el mismo angulo).
angular_features = [
    "PRI_tau_phi",
    "PRI_lep_phi",
    "PRI_met_phi",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_phi",
]

# Discretas: cardinalidad chica. PRI_jet_num toma valores {0, 1, 2, 3}.
discrete_features = ["PRI_jet_num"]

# Columnas que tienen -999 (missing). Generan flags binarios is_missing.
features_with_missing = [
    "DER_mass_MMC",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_lep_eta_centrality",
    "PRI_jet_leading_pt",
    "PRI_jet_leading_eta",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta",
    "PRI_jet_subleading_phi",
]


# ==============================================================================
# Transformer para features angulares
# ==============================================================================

class SinCosTransformer(BaseEstimator, TransformerMixin):
    """Convierte angulos en (sin, cos) para preservar la circularidad."""

    def fit(self, X, y=None):
        # Necesario para que check_is_fitted() de sklearn 1.8 lo considere
        # ajustado: requiere al menos un atributo terminado en "_".
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1] if X.ndim > 1 else 1
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.hstack([np.sin(X), np.cos(X)])


# ==============================================================================
# Pipelines por grupo de features
# ==============================================================================

# Heavy-tailed: imputa con mediana (ignorando -999), aplica log1p, estandariza.
heavy_tailed_pipe = Pipeline([
    ("imputer", SimpleImputer(missing_values=-999, strategy="median")),
    ("log", FunctionTransformer(np.log1p, validate=False)),
    ("scaler", StandardScaler()),
])

# Normal-like: imputa con mediana y estandariza.
normal_pipe = Pipeline([
    ("imputer", SimpleImputer(missing_values=-999, strategy="median")),
    ("scaler", StandardScaler()),
])

# Angular: imputa con 0 las que falten (no hay jet) y mapea a (sin, cos).
angular_pipe = Pipeline([
    ("imputer", SimpleImputer(missing_values=-999, strategy="constant", fill_value=0.0)),
    ("sincos", SinCosTransformer()),
])

# Discreta: one-hot encoding sobre PRI_jet_num.
discrete_pipe = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Binarias derivadas: flags is_missing (-999 -> True) por columna afectada.
binary_missing_pipe = Pipeline([
    ("indicator", MissingIndicator(missing_values=-999, features="all")),
])


# ==============================================================================
# ColumnTransformer combinado para todo el dataset
# ==============================================================================

preprocessor_full = ColumnTransformer(
    transformers=[
        ("heavy", heavy_tailed_pipe, heavy_tailed_features),
        ("normal", normal_pipe, normal_features),
        ("angular", angular_pipe, angular_features),
        ("discrete", discrete_pipe, discrete_features),
        ("missing_flags", binary_missing_pipe, features_with_missing),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
)


# Pipelines mas normales.
pipelines = [
    (
        "median_standard",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
    ),
    (
        "median_robust",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]),
    ),
    (
        "median_minmax",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]),
    ),

    # Pipelines un poco mas jugados.
    (
        "knn_standard",
        Pipeline([
            ("imputer", KNNImputer(n_neighbors=5)),
            ("scaler", StandardScaler()),
        ]),
    ),
    (
        "power_standard",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("power", PowerTransformer()),
            ("scaler", StandardScaler()),
        ]),
    ),
    (
        "quantile_robust",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=42)),
            ("scaler", RobustScaler()),
        ]),
    ),
    (
        "pca_standard",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
        ]),
    ),
]

models = [
    Modelo(
        "logreg",
        LogisticRegression(max_iter=1500, class_weight="balanced"),
    ),
    Modelo(
        "random_forest",
        RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),
    ),
    Modelo(
        "gradient_boosting",
        GradientBoostingClassifier(random_state=42),
    ),
]

# ==============================================================================
# ==============================================================================
# ==============================================================================

class AvgJetPtTransformer(BaseEstimator, TransformerMixin):
    """Agrega la columna avg_jet_pt: PRI_jet_all_pt / PRI_jet_num cuando hay jets, 0 si no."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        jet_num = X["PRI_jet_num"]
        jet_all_pt = X["PRI_jet_all_pt"]
        X["avg_jet_pt"] = np.where(jet_num == 0, 0.0, jet_all_pt / jet_num)
        return X


class LogTransformFeatures(BaseEstimator, TransformerMixin):
    """Aplica log1p(x) a las columnas indicadas, crea columnas log_{nombre} y elimina las originales.

    Preserva NaN para que el imputer los maneje despues.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        columns = self.columns or []
        for col in columns:
            if col not in X.columns:
                continue
            X[f"log_{col}"] = np.where(X[col].isna() | (X[col] == -999), np.nan, np.log1p(X[col]))
            X = X.drop(columns=[col])
        return X


class DropFeatures(BaseEstimator, TransformerMixin):
    """Elimina las columnas indicadas del DataFrame."""

    def _init_(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        columns = self.columns or []
        to_drop = [col for col in columns if col in X.columns]
        return X.drop(columns=to_drop)


class DropHighlyCorrelatedFeatures(BaseEstimator, TransformerMixin):
    """Elimina features con correlacion de Pearson superior al umbral.

    Aprende durante fit() cuales columnas eliminar y aplica la misma
    eliminacion en transform().
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
        )
        self.to_drop_ = [
            col for col in upper.columns if (upper[col] > self.threshold).any()
        ]
        return self

    def transform(self, X):
        X = X.copy()
        to_drop = [col for col in self.to_drop_ if col in X.columns]
        return X.drop(columns=to_drop)
    
# ==============================================================================
# ==============================================================================
# ==============================================================================

pipe_1 = Pipeline([
    ("avg_jet_pt", AvgJetPtTransformer()),
    ("log_transform", LogTransformFeatures(columns=heavy_tailed_features)),
    ("drop_correlated", DropHighlyCorrelatedFeatures(threshold=0.95)),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

pipe_1_param_grid = {
    "preprocessing__drop_correlated__threshold": [0.90, 0.95, 0.98],
    "preprocessing__imputer__strategy": ["median", "most_frequent"],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False]
}

# ============================================================

pipe_2 = Pipeline([
    ("avg_jet_pt", AvgJetPtTransformer()),
    ("log_transform", LogTransformFeatures(columns=heavy_tailed_features)),
    ("drop_correlated", DropHighlyCorrelatedFeatures()),
    ("imputer", SimpleImputer()),
    ("scaler", RobustScaler()),
])

pipe_2_param_grid = {
    "preprocessing__drop_correlated__threshold": uniform(0.85, 0.14),
    "preprocessing__imputer__strategy": ["median", "most_frequent"],
    "preprocessing__scaler__with_centering": [True, False],
    "preprocessing__scaler__with_scaling": [True, False],
    "preprocessing__scaler__unit_variance": [True, False],
    "preprocessing__scaler__quantile_range": [
        (10.0, 90.0),
        (20.0, 80.0),
        (25.0, 75.0),
        (30.0, 70.0),
    ],
}

# ============================================================

pipe_3 = Pipeline([
    ("avg_jet_pt", AvgJetPtTransformer()),
    ("log_transform", LogTransformFeatures(columns=heavy_tailed_features)),
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler()),
])

pipe_3_param_grid = {
    "preprocessing__imputer__strategy": ["mean", "median", "most_frequent"],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False],
}

# ============================================================

pipe_4 = Pipeline([
    ("indicator", MissingIndicator(missing_values=-999, features="all")),
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler()),
])

pipe_4_param_grid = {
    "preprocessing__imputer__strategy": ["mean", "median", "most_frequent"],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False],
}

# ============================================================

pipe_5 = Pipeline([
    ("imputer", KNNImputer()),
    ("scaler", StandardScaler()),
])

pipe_5_param_grid = {
    "preprocessing__imputer__n_neighbors": randint(2, 21),
    "preprocessing__imputer__weights": ["uniform", "distance"],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False],
}

# ============================================================

pipe_6 = Pipeline([
    ("imputer", SimpleImputer()),
    ("power", PowerTransformer()),
    ("scaler", StandardScaler()),
])

pipe_6_param_grid = {
    "preprocessing__imputer__strategy": ["mean", "median", "most_frequent"],
    "preprocessing__power__method": ["yeo-johnson", "box-cox"],
    "preprocessing__power__standardize": [True, False],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False],
}

# ============================================================

pipe_7 = Pipeline([
    ("imputer", SimpleImputer()),
    ("quantile", QuantileTransformer(
        random_state=42
    )),
    ("scaler", RobustScaler()),
])

pipe_7_param_grid = {
    "preprocessing__imputer__strategy": ["mean", "median", "most_frequent"],

    "preprocessing__quantile__n_quantiles": randint(50, 301),
    "preprocessing__quantile__output_distribution": ["normal", "uniform"],
    "preprocessing__quantile__subsample": [10_000, 50_000, 100_000, None],

    "preprocessing__scaler__with_centering": [True, False],
    "preprocessing__scaler__with_scaling": [True, False],
    "preprocessing__scaler__unit_variance": [True, False],
    "preprocessing__scaler__quantile_range": [
        (10.0, 90.0),
        (20.0, 80.0),
        (25.0, 75.0),
        (30.0, 70.0),
    ],
}

# ============================================================

pipe_8 = Pipeline([
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler()),
    ("pca", PCA(random_state=42)),
])

pipe_8_param_grid = {
    "preprocessing__imputer__strategy": ["mean", "median", "most_frequent"],
    "preprocessing__scaler__with_mean": [True, False],
    "preprocessing__scaler__with_std": [True, False],
    "preprocessing__pca__n_components": uniform(0.80, 0.19),
    "preprocessing__pca__svd_solver": ["full", "auto", "randomized"],
    "preprocessing__pca__whiten": [True, False]
}

# ==============================================================================
# ==============================================================================
# ==============================================================================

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
    "model__subsample": uniform(0.5, 0.5),   # entre 0.5 y 1.0
    "model__max_features": [None, "sqrt", "log2"],
}

random_forest_param_grid = {
    "model__n_estimators": randint(100, 801),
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
    "model__subsample": uniform(0.5, 0.5),         # entre 0.5 y 1.0
    "model__colsample_bytree": uniform(0.5, 0.5),  # entre 0.5 y 1.0
    "model__gamma": loguniform(1e-4, 1e1),
    "model__reg_alpha": loguniform(1e-5, 1e1),
    "model__reg_lambda": loguniform(1e-3, 1e2),
}

adaboost_param_grid = {
    "model__n_estimators": randint(50, 401),
    "model__learning_rate": loguniform(1e-3, 1.0),
}

logreg_param_grid = {
    "model__C": loguniform(1e-4, 1e2),
    "model__penalty": ["l1", "l2"],
    "model__solver": ["liblinear", "saga"],
    "model__class_weight": [None, "balanced"],
    "model__max_iter": randint(200, 2001),
}