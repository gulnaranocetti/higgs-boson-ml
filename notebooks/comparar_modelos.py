"""
Compara distintos modelos x pipelines de preprocesamiento sobre el dataset
entero, con busqueda de hiperparametros via RandomizedSearchCV.

Pipeline de la corrida:
  1. Carga data/training.csv (250k eventos).
  2. Genera StratifiedKFold una sola vez -> mismos folds para todas las combinaciones.
  3. Para cada (pipeline, modelo):
       - RandomizedSearchCV optimizando ROC AUC (estable, no necesita pesos).
       - Re-fit del mejor estimador sobre todo X (lo hace sklearn con refit=True).
       - AMS out-of-fold usando los pesos correctos via cross_val_predict.
  4. Guarda cada mejor modelo en modelos_prueba/ y un CSV con la comparacion.

Uso:
    python notebooks/comparar_modelos.py

Ajustar N_ITER y SUBSAMPLE para correr rapido la primera vez. Con los defaults
puede tardar varias horas; bajar a N_ITER=5 y SUBSAMPLE=50000 para una prueba.
"""

import sys
import warnings
from pathlib import Path
from time import perf_counter

# Silenciar deprecations ruidosas de sklearn 1.8 (penalty deprecated en LogReg, etc.).
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
# RuntimeWarning de log1p sobre -999 (LogTransformFeatures aplicado pre-imputer).
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*log1p.*")

# Asegura que la raiz del repo, notebooks/ y src/comet/ esten en sys.path,
# para poder importar utils.py, data_preprocessing.py, config.py y tracker.py
# corriendo desde cualquier cwd.
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
notebooks_dir = repo_root / "notebooks"
if str(notebooks_dir) not in sys.path:
    sys.path.insert(0, str(notebooks_dir))
src_comet_dir = repo_root / "src" / "comet"
if str(src_comet_dir) not in sys.path:
    sys.path.insert(0, str(src_comet_dir))

# comet_ml debe importarse antes que sklearn para que el auto-logging funcione.
from comet_ml import Experiment

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.metrics import get_scorer, precision_recall_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from utils import ams_score, get_stratified_folds
from data_preprocessing import (
    gradient_boosting_param_grid,
    pipe_2,
    pipe_2_param_grid,
    pipe_4,
    pipe_4_param_grid,
    pipe_6,
    pipe_6_param_grid,
    preprocessor_full,
    random_forest_param_grid,
    xgboost_param_grid,
)
from config import WORKSPACE
from tracker import get_next_version


# =============================================================================
# Configuracion
# =============================================================================
DATA_PATH = repo_root / "data" / "training.csv"
OUTPUT_DIR = repo_root / "modelos_prueba"
RESULTS_CSV = OUTPUT_DIR / "comparacion_modelos.csv"

# Iteraciones de RandomizedSearchCV por combinacion (subir para mejor exploracion).
N_ITER = 15

# Cantidad de folds estratificados para CV.
N_FOLDS = 5

# Para correr rapido una primera prueba: poner un numero (ej 50000) y se subsamplea.
# None = usar el dataset entero (250k).
SUBSAMPLE = None

# Metrica con la que la busqueda de hiperparametros decide el ganador.
# ROC AUC es estable, no depende de threshold y es buen proxy de AMS.
SCORER = get_scorer("average_precision")
SCORING_NAME = "average_precision"

RANDOM_STATE = 42
N_JOBS = -1  # paraleliza folds + iteraciones; bajar si se queda sin RAM

# Cambiar a True cuando se pase a fine-tuning (cambia el proyecto y la tag de Comet).
ES_FASE_TUNING = False


# =============================================================================
# Modelos a comparar (cada uno con su param_grid)
# =============================================================================
MODELOS = [
    (
        "random_forest",
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        random_forest_param_grid,
    ),
    (
        "gradient_boosting",
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        gradient_boosting_param_grid,
    ),
    (
        "xgboost",
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
            tree_method="hist",
        ),
        xgboost_param_grid,
    ),
]


# =============================================================================
# Pipelines de preprocesamiento a comparar
# =============================================================================

PIPELINES = [
    ("preprocessor_full", preprocessor_full, {}),
    ("pipe_simple", pipe_4, pipe_4_param_grid),
    ("pipe_log_drop_corr", pipe_2, pipe_2_param_grid),
    ("pipe_power", pipe_6, pipe_6_param_grid),
]


# =============================================================================
# Carga y preparacion de datos
# =============================================================================
def _select(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def normalizar_pesos(Y, weights):
    """Escala pesos fisicos para que señal y fondo aporten igual al training.

    Los pesos crudos suman ~410k para fondo y ~690 para señal: pasarlos
    directo como sample_weight haria que el modelo prediga todo como fondo.
    Esta funcion los normaliza dentro de cada clase para que
    sum(w_señal) == sum(w_fondo) == n/2, preservando la importancia relativa
    *dentro* de cada clase (un evento de peso 3 sigue valiendo 3x mas que
    uno de peso 1 dentro de su clase). El ratio cruzado señal/fondo se
    mantiene en el AMS final, que usa los pesos crudos.
    """
    w = weights.copy().astype(float)
    n = len(Y)
    mask_s = (Y == 1)
    mask_b = (Y == 0)
    w[mask_s] *= n / (2.0 * w[mask_s].sum())
    w[mask_b] *= n / (2.0 * w[mask_b].sum())
    return w


def evaluar_ams_oof(best_estimator, X, Y, weights, weights_train_norm, folds, thresholds=None):
    """AMS out-of-fold con busqueda del threshold optimo.

    Hace CV manual con predict_proba para obtener probabilidades OOF y luego
    barre thresholds buscando el que maximiza AMS. Devuelve:
      (best_ams, best_threshold, ams_default_at_0.5, Y_proba_oof)

    El loop manual evita el bug de paralelismo anidado de cross_val_predict +
    ColumnTransformer en sklearn 1.8.

    Parametros:
      weights:            pesos fisicos crudos (solo para calcular AMS final)
      weights_train_norm: pesos balanceados entre clases (para entrenar cada
                          fold via sample_weight, ver normalizar_pesos)
    """
    if thresholds is None:
        # 50 puntos entre 0.05 y 0.95. El optimo de Higgs suele estar en 0.7-0.9.
        thresholds = np.linspace(0.05, 0.95, 50)

    Y_proba_oof = np.empty(len(Y), dtype=float)
    for fold_i, (train_idx, val_idx) in enumerate(folds, start=1):
        est = clone(best_estimator)
        # model__sample_weight enruta los pesos al clasificador final del
        # Pipeline (no al preprocesador). Cada arbol/iteracion los usa para
        # ponderar impureza/gradiente: muestras con mas peso pesan mas en
        # cada split. No es leakage: el modelo nunca ve weight como feature,
        # solo como factor de ponderacion durante el entrenamiento.
        est.fit(
            _select(X, train_idx),
            Y[train_idx],
            model__sample_weight=weights_train_norm[train_idx],
        )
        Y_proba_oof[val_idx] = est.predict_proba(_select(X, val_idx))[:, 1]
        print(f"    fold {fold_i}/{len(folds)} listo")

    # Barrido de thresholds sobre las probabilidades OOF.
    best_ams = -np.inf
    best_threshold = 0.5
    for t in thresholds:
        Y_pred_t = (Y_proba_oof >= t).astype(int)
        try:
            ams_t = ams_score(Y, Y_pred_t, weights=weights)
        except ValueError:
            # radicand < 0 con muy pocos eventos seleccionados -> saltar
            continue
        if ams_t > best_ams:
            best_ams = ams_t
            best_threshold = float(t)

    # AMS al threshold default 0.5 para comparar la mejora.
    Y_pred_05 = (Y_proba_oof >= 0.5).astype(int)
    try:
        ams_default = ams_score(Y, Y_pred_05, weights=weights)
    except ValueError:
        ams_default = float("nan")

    return float(best_ams), best_threshold, float(ams_default), Y_proba_oof


def cargar_datos():
    print(f"[data] cargando {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, index_col="EventId")

    if SUBSAMPLE is not None:
        df = df.sample(n=SUBSAMPLE, random_state=RANDOM_STATE)
        print(f"[data] subsample activo: {SUBSAMPLE} filas")

    Y = (df["Label"] == "s").astype(int).to_numpy()
    weights = df["Weight"].to_numpy(dtype=float)
    X = df.drop(columns=["Label", "Weight"])

    print(f"[data] X={X.shape}, positivos={Y.mean():.3f}")
    return X, Y, weights


# =============================================================================
# Loop de comparacion
# =============================================================================
def main():
    X, Y, weights = cargar_datos()

    # Pesos balanceados para training (señal y fondo aportan igual al fit).
    weights_train_norm = normalizar_pesos(Y, weights)
    print(
        f"[pesos] crudos: sum_signal={weights[Y==1].sum():.1f}, "
        f"sum_bkg={weights[Y==0].sum():.1f}"
    )
    print(
        f"[pesos] norm:   sum_signal={weights_train_norm[Y==1].sum():.1f}, "
        f"sum_bkg={weights_train_norm[Y==0].sum():.1f} (deben ser iguales)"
    )

    folds = get_stratified_folds(Y, n_splits=N_FOLDS, random_state=RANDOM_STATE)
    print(f"[cv] {N_FOLDS} folds estratificados generados\n")

    # Configuracion del proyecto Comet segun la fase.
    if ES_FASE_TUNING:
        p_name = "Tuneo de Hiperparametros"
        fase_tag = "fine-tuning"
    else:
        p_name = "Seleccion de Modelos Cruda"
        fase_tag = "model-selection"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    resultados = []

    total = len(PIPELINES) * len(MODELOS)
    contador = 0

    for pipe_name, pipe, pipe_grid in PIPELINES:
        for model_name, model, model_grid in MODELOS:
            contador += 1
            tag = f"{pipe_name}__{model_name}"
            print(f"=== [{contador}/{total}] {tag} ===")

            estimator = Pipeline([
                ("preprocessing", pipe),
                ("model", model),
            ])

            # Los param_grids ya vienen con prefijo preprocessing__ y model__.
            param_distributions = {**pipe_grid, **model_grid}

            search = RandomizedSearchCV(
                estimator,
                param_distributions=param_distributions,
                n_iter=N_ITER,
                cv=folds,
                scoring=SCORER,
                n_jobs=N_JOBS,
                refit=True,
                random_state=RANDOM_STATE,
                verbose=1,
                error_score=np.nan,  # si una combinacion falla, sigue con las otras
                return_train_score=False,
            )

            t0 = perf_counter()
            try:
                search.fit(X, Y)
            except Exception as exc:
                print(f"  FALLO el search: {exc}\n")
                continue
            elapsed_search = perf_counter() - t0

            best = search.best_estimator_

            # AMS out-of-fold con busqueda del threshold optimo.
            t0 = perf_counter()
            Y_proba_oof = None
            try:
                ams, best_threshold, ams_default, Y_proba_oof = evaluar_ams_oof(
                    best, X, Y, weights, weights_train_norm, folds
                )
            except Exception as exc:
                print(f"  FALLO el calculo de AMS: {exc}\n")
                ams = float("nan")
                best_threshold = float("nan")
                ams_default = float("nan")
            elapsed_ams = perf_counter() - t0

            saved_path = OUTPUT_DIR / f"{tag}.joblib"
            dump(best, saved_path)

            # Logueo a Comet: una experiment por (pipeline, modelo).
            try:
                exp = Experiment(project_name=p_name, workspace=WORKSPACE)
                exp.add_tag(fase_tag)
                exp.add_tag(pipe_name)
                exp.add_tag(model_name)
                v = get_next_version(tag)
                exp.set_name(f"{tag}-v{v}")

                exp.log_parameters(search.best_params_)
                exp.log_metric("average_precision", float(search.best_score_))
                exp.log_metric("AMS", float(ams))
                exp.log_metric("AMS_at_05", float(ams_default))
                exp.log_metric("best_threshold", float(best_threshold))
                exp.log_metric("search_seconds", float(elapsed_search))
                exp.log_metric("ams_seconds", float(elapsed_ams))

                # Curva PR desde probabilidades OOF (consistente con average_precision).
                if Y_proba_oof is not None:
                    precision, recall, _ = precision_recall_curve(Y, Y_proba_oof)
                    exp.log_curve("pr_curve", x=recall.tolist(), y=precision.tolist())

                exp.log_model(tag, str(saved_path))
                exp.end()
                print(f"  comet:         logueado como {tag}-v{v}")
            except Exception as exc:
                print(f"  comet:         FALLO el logging ({exc})")

            resultados.append({
                "pipeline": pipe_name,
                "modelo": model_name,
                f"best_{SCORING_NAME}": float(search.best_score_),
                "ams_default_05": float(ams_default),
                "ams_oof": float(ams),
                "best_threshold": float(best_threshold),
                "best_params": search.best_params_,
                "search_seconds": round(elapsed_search, 1),
                "ams_seconds": round(elapsed_ams, 1),
                "saved_path": str(saved_path),
            })

            print(f"  best {SCORING_NAME}:  {search.best_score_:.4f}")
            print(f"  ams @ 0.5:     {ams_default:.4f}")
            print(f"  ams optimo:    {ams:.4f}  (threshold={best_threshold:.3f})")
            print(f"  search took:   {elapsed_search:.1f}s")
            print(f"  guardado en:   {saved_path}\n")

    if not resultados:
        print("No hubo resultados validos.")
        return

    df_res = pd.DataFrame(resultados).sort_values("ams_oof", ascending=False)
    df_res.to_csv(RESULTS_CSV, index=False)

    print("=" * 70)
    print(f"Tabla comparativa guardada en {RESULTS_CSV}")
    print("=" * 70)
    cols_print = [
        "pipeline", "modelo", f"best_{SCORING_NAME}",
        "ams_default_05", "ams_oof", "best_threshold",
    ]
    print(df_res[cols_print].to_string(index=False))


if __name__ == "__main__":
    main()
