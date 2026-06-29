"""
Re-entrena la mejor configuracion (xgboost + pipe_log_drop_corr) y registra
la curva de aprendizaje en Comet.

Los hiperparametros se recuperan desde el .joblib generado por
`comparar_modelos_completo.py` (ranking #1 del dataset completo), clonando
el pipeline para tener un estimador no-entrenado con los mismos params.

Uso:
    python notebooks/curva_aprendizaje_xgboost.py

Bajar SUBSAMPLE a un numero (ej 50000) para una prueba rapida; con el dataset
entero la curva entera (10 puntos x 5 folds = 50 fits) puede tardar bastante.
"""

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from time import perf_counter

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*log1p.*")

repo_root = Path(__file__).resolve().parent.parent
for _p in (repo_root, repo_root / "notebooks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ============================================================================
# Credenciales Comet: se leen de variables de entorno para no hardcodearlas.
# Setear antes de correr:
#   PowerShell:  $env:COMET_API_KEY = "tu_api_key"
#   Bash:        export COMET_API_KEY=tu_api_key
# ============================================================================
COMET_API_KEY = os.environ.get("COMET_API_KEY", "")
COMET_WORKSPACE = os.environ.get("COMET_WORKSPACE", "kaggle-higgs-boson-2026")

# comet_ml debe importarse antes que sklearn para el auto-logging.
from comet_ml import Experiment

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score

# Registra las clases custom (AvgJetPtTransformer, LogTransformFeatures, etc.)
# en sys.modules para que joblib.load() pueda deserializarlas.
import data_preprocessing  # noqa: F401
from utils import ams_score, get_stratified_folds


# ============================================================================
# Configuracion
# ============================================================================
DATA_PATH = repo_root / "data" / "training.csv"
BEST_MODEL_PATH = (
    repo_root / "notebooks" / "resultados_comparacion" / "modelos"
    / "full_pipe_log_drop_corr__xgboost.joblib"
)
OUTPUT_DIR = repo_root / "notebooks" / "resultados_comparacion"

RANDOM_STATE = 42
N_FOLDS = 5
SCORING = "average_precision"

# Fracciones del fold-train que se evaluan. 10 puntos de 10% a 100%.
TRAIN_SIZES = np.linspace(0.1, 1.0, 10)

# None = dataset entero (~250k). Numero = subsample para prueba rapida.
SUBSAMPLE = None
N_JOBS = -1

PROJECT_NAME = "Curva de Aprendizaje"
TAG = "pipe_log_drop_corr__xgboost"


# ============================================================================
# Carga de datos (mismo flow que comparar_modelos_completo.py)
# ============================================================================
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


# ============================================================================
# Helpers
# ============================================================================
def hp_relevantes(pipeline):
    """Devuelve solo los params 'tuneables' del pipeline: model__* y los
    sub-params de cada step del preprocessing (no los objetos completos)."""
    out = {}
    for k, v in pipeline.get_params().items():
        if k.startswith("model__"):
            out[k] = v
        elif k.startswith("preprocessing__") and k.count("__") >= 2:
            out[k] = v
    return out


def _select(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _fit_one(estimator, X, Y, sub_idx, val_idx):
    """Entrena en sub_idx (subsample del fold-train), evalua AP en train y
    devuelve probas en val para que el caller las acumule y compute AMS-OOF."""
    est = clone(estimator)
    t0 = perf_counter()
    est.fit(_select(X, sub_idx), Y[sub_idx])
    fit_time = perf_counter() - t0
    train_proba = est.predict_proba(_select(X, sub_idx))[:, 1]
    val_proba = est.predict_proba(_select(X, val_idx))[:, 1]
    return {
        "fit_time": fit_time,
        "train_ap": float(average_precision_score(Y[sub_idx], train_proba)),
        "val_ap": float(average_precision_score(Y[val_idx], val_proba)),
        "val_idx": val_idx,
        "val_proba": val_proba,
    }


def learning_curve_with_ams(
    estimator, X, Y, weights, train_sizes_frac, folds,
    random_state=42, n_jobs=-1, thresholds=None,
):
    """Curva de aprendizaje que ademas devuelve AMS-OOF por cada tamano.

    Por cada train_size:
      - subsamplea el train_idx de cada fold (subsets anidados: el de 20k
        esta contenido en el de 40k), fittea, captura predict_proba en val.
      - concatena las probas de los 5 folds -> probas OOF que cubren todo Y.
      - barre 50 thresholds entre 0.05 y 0.95 buscando el AMS optimo.

    Devuelve un dict con arrays paralelos:
      train_sizes_abs, train_scores, val_scores, fit_times (shape: n_sizes x n_folds)
      ams_optimal, ams_at_05, best_thresholds (shape: n_sizes)
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 50)

    n_sizes = len(train_sizes_frac)
    n_folds = len(folds)

    # Pre-shuffle del train_idx de cada fold con un seed propio: garantiza
    # subsets anidados (n_train=20k es prefijo de n_train=40k) y aleatorios.
    rng = np.random.RandomState(random_state)
    shuffled_trains = []
    for train_idx, _ in folds:
        sh = np.array(train_idx, copy=True)
        rng.shuffle(sh)
        shuffled_trains.append(sh)

    n_train_min = min(len(t) for t in shuffled_trains)
    train_sizes_abs = (np.asarray(train_sizes_frac) * n_train_min).astype(int)

    # Construyo la lista de (i_size, i_fold, sub_idx, val_idx) y lanzo en paralelo.
    jobs = []
    for i_size, n_train in enumerate(train_sizes_abs):
        for i_fold, (_, val_idx) in enumerate(folds):
            sub_idx = shuffled_trains[i_fold][:n_train]
            jobs.append((i_size, i_fold, sub_idx, val_idx))

    print(f"  lanzando {len(jobs)} fits en paralelo (n_jobs={n_jobs})")
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_fit_one)(estimator, X, Y, sub_idx, val_idx)
        for _, _, sub_idx, val_idx in jobs
    )

    # Re-organizo en matrices.
    train_scores = np.zeros((n_sizes, n_folds))
    val_scores = np.zeros((n_sizes, n_folds))
    fit_times = np.zeros((n_sizes, n_folds))
    probas_oof = np.full((n_sizes, len(Y)), np.nan)

    for (i_size, i_fold, _, _), res in zip(jobs, results):
        train_scores[i_size, i_fold] = res["train_ap"]
        val_scores[i_size, i_fold] = res["val_ap"]
        fit_times[i_size, i_fold] = res["fit_time"]
        probas_oof[i_size, res["val_idx"]] = res["val_proba"]

    # AMS por tamano: barrer threshold sobre las probas OOF (cubren todo Y
    # porque cada fila aparece como val exactamente en un fold).
    ams_optimal = np.zeros(n_sizes)
    ams_at_05 = np.zeros(n_sizes)
    best_thresholds = np.zeros(n_sizes)

    for i_size in range(n_sizes):
        probas = probas_oof[i_size]
        if np.isnan(probas).any():
            n_nan = int(np.isnan(probas).sum())
            print(f"  WARN: train_size={train_sizes_abs[i_size]} tiene {n_nan} probas faltantes")

        best_ams_val = -np.inf
        best_t = 0.5
        for t in thresholds:
            try:
                a = ams_score(Y, (probas >= t).astype(int), weights=weights)
            except ValueError:
                continue
            if a > best_ams_val:
                best_ams_val = a
                best_t = float(t)
        ams_optimal[i_size] = best_ams_val
        best_thresholds[i_size] = best_t
        try:
            ams_at_05[i_size] = ams_score(Y, (probas >= 0.5).astype(int), weights=weights)
        except ValueError:
            ams_at_05[i_size] = float("nan")

    return {
        "train_sizes_abs": train_sizes_abs,
        "train_scores": train_scores,
        "val_scores": val_scores,
        "fit_times": fit_times,
        "ams_optimal": ams_optimal,
        "ams_at_05": ams_at_05,
        "best_thresholds": best_thresholds,
    }


# ============================================================================
# Main
# ============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Recuperar hiperparametros del mejor modelo guardado.
    print(f"[modelo] cargando {BEST_MODEL_PATH}")
    best_pipeline = joblib.load(BEST_MODEL_PATH)
    pipeline = clone(best_pipeline)  # mismos hp, sin fit

    hp = hp_relevantes(pipeline)
    print("[modelo] hiperparametros restaurados:")
    for k in sorted(hp):
        print(f"  {k} = {hp[k]}")

    # 2) Cargar datos y folds compartidos con la comparacion original.
    X, Y, weights = cargar_datos()
    folds = get_stratified_folds(Y, n_splits=N_FOLDS, random_state=RANDOM_STATE)
    print(f"[cv] {N_FOLDS} folds estratificados generados")

    # 3) Computar la curva de aprendizaje + AMS por tamano.
    print(f"\n[learning_curve] {len(TRAIN_SIZES)} puntos x {N_FOLDS} folds "
          f"= {len(TRAIN_SIZES) * N_FOLDS} fits")
    t0 = perf_counter()
    out = learning_curve_with_ams(
        pipeline, X, Y, weights,
        train_sizes_frac=TRAIN_SIZES,
        folds=folds,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    elapsed = perf_counter() - t0
    print(f"[learning_curve] terminado en {elapsed:.1f}s")

    train_sizes_abs = out["train_sizes_abs"]
    train_scores, val_scores = out["train_scores"], out["val_scores"]
    fit_times = out["fit_times"]
    ams_optimal, ams_at_05 = out["ams_optimal"], out["ams_at_05"]
    best_thresholds = out["best_thresholds"]

    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)
    fit_time_mean = fit_times.mean(axis=1)

    print("\n  size       train_ap          val_ap            ams_opt  thr   ams@.5  fit_s")
    for n, tm, ts, vm, vs, am, bt, a5, ft in zip(
        train_sizes_abs, train_mean, train_std, val_mean, val_std,
        ams_optimal, best_thresholds, ams_at_05, fit_time_mean,
    ):
        print(
            f"  {n:8d}   {tm:.4f}+-{ts:.4f}  {vm:.4f}+-{vs:.4f}  "
            f"{am:6.3f}  {bt:.2f}  {a5:6.3f}  {ft:5.1f}"
        )

    # 4) Persistir CSV con todos los puntos (AP + AMS).
    df_curve = pd.DataFrame({
        "train_size": train_sizes_abs,
        "train_ap_mean": train_mean,
        "train_ap_std": train_std,
        "val_ap_mean": val_mean,
        "val_ap_std": val_std,
        "ams_optimal": ams_optimal,
        "ams_at_05": ams_at_05,
        "best_threshold": best_thresholds,
        "fit_time_mean_s": fit_time_mean,
    })
    csv_path = OUTPUT_DIR / f"learning_curve_{TAG}.csv"
    df_curve.to_csv(csv_path, index=False)
    print(f"[csv] datos guardados en {csv_path}")

    # 5) Plots (AP y AMS en dos paneles).
    png_path = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Panel izq: average_precision (train/val).
        ax1.plot(train_sizes_abs, train_mean, "o-", color="C0", label="train")
        ax1.fill_between(
            train_sizes_abs, train_mean - train_std, train_mean + train_std,
            alpha=0.2, color="C0",
        )
        ax1.plot(train_sizes_abs, val_mean, "o-", color="C1", label="val (CV)")
        ax1.fill_between(
            train_sizes_abs, val_mean - val_std, val_mean + val_std,
            alpha=0.2, color="C1",
        )
        ax1.set_xlabel("tamano de training")
        ax1.set_ylabel("average_precision")
        ax1.set_title("AP train vs val")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Panel der: AMS (optimal vs default 0.5).
        ax2.plot(train_sizes_abs, ams_optimal, "o-", color="C2", label="AMS optimal threshold")
        ax2.plot(train_sizes_abs, ams_at_05, "s--", color="C3", label="AMS @ 0.5")
        ax2.set_xlabel("tamano de training")
        ax2.set_ylabel("AMS")
        ax2.set_title("AMS-OOF vs tamano de training")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.suptitle(f"Curva de aprendizaje - {TAG}")
        fig.tight_layout()
        png_path = OUTPUT_DIR / f"learning_curve_{TAG}.png"
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        print(f"[plot] imagen guardada en {png_path}")
    except Exception as exc:
        print(f"[plot] no se pudo generar el plot: {exc}")

    # 6) Loguear todo a Comet.
    if not COMET_API_KEY:
        print("\n[comet] COMET_API_KEY no esta definida; se omite el logging a Comet.")
        return
    try:
        exp = Experiment(
            api_key=COMET_API_KEY,
            project_name=PROJECT_NAME,
            workspace=COMET_WORKSPACE,
        )
        exp.add_tag("learning-curve")
        exp.add_tag("pipe_log_drop_corr")
        exp.add_tag("xgboost")
        v = datetime.now().strftime("%Y%m%d-%H%M%S")
        exp.set_name(f"{TAG}-{v}")

        # Hiperparametros (stringify para que Comet los acepte siempre).
        exp.log_parameters({k: str(val) for k, val in hp.items()})
        exp.log_parameter("cv_folds", N_FOLDS)
        exp.log_parameter("scoring", SCORING)
        exp.log_parameter("n_train_sizes", len(TRAIN_SIZES))
        exp.log_parameter("subsample", str(SUBSAMPLE))
        exp.log_parameter("source_model", str(BEST_MODEL_PATH))
        exp.log_metric("learning_curve_seconds", elapsed)
        exp.log_metric("final_val_ap", float(val_mean[-1]))
        exp.log_metric("final_train_ap", float(train_mean[-1]))
        exp.log_metric("gap_train_val", float(train_mean[-1] - val_mean[-1]))
        exp.log_metric("final_ams_optimal", float(ams_optimal[-1]))
        exp.log_metric("final_ams_at_05", float(ams_at_05[-1]))
        exp.log_metric("final_best_threshold", float(best_thresholds[-1]))

        # Curvas mean por tamano (Comet las muestra como graficos).
        exp.log_curve("learning_curve_train_ap",
                      x=train_sizes_abs.tolist(), y=train_mean.tolist())
        exp.log_curve("learning_curve_val_ap",
                      x=train_sizes_abs.tolist(), y=val_mean.tolist())
        exp.log_curve("learning_curve_ams_optimal",
                      x=train_sizes_abs.tolist(), y=ams_optimal.tolist())
        exp.log_curve("learning_curve_ams_at_05",
                      x=train_sizes_abs.tolist(), y=ams_at_05.tolist())

        # Metricas con step = train_size: Comet las grafica como serie.
        for n, tm, vm, am, a5, bt, ft in zip(
            train_sizes_abs, train_mean, val_mean,
            ams_optimal, ams_at_05, best_thresholds, fit_time_mean,
        ):
            exp.log_metric("train_ap", float(tm), step=int(n))
            exp.log_metric("val_ap", float(vm), step=int(n))
            exp.log_metric("ams_optimal", float(am), step=int(n))
            exp.log_metric("ams_at_05", float(a5), step=int(n))
            exp.log_metric("best_threshold", float(bt), step=int(n))
            exp.log_metric("fit_time_s", float(ft), step=int(n))

        # Assets adjuntos.
        exp.log_asset(str(csv_path), file_name=csv_path.name)
        if png_path is not None:
            exp.log_image(str(png_path), name="learning_curve")

        exp.end()
        print(f"\n[comet] experiment logueado como {TAG}-{v}")
    except Exception as exc:
        print(f"\n[comet] FALLO el logging: {exc}")


if __name__ == "__main__":
    main()
