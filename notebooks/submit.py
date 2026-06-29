"""
submit.py — genera submission.csv para el Higgs Challenge usando los modelos
por jet entrenados por experimentos_por_jet.py.

Lee resultados_por_jet/submission_config.json para saber, por cada jet:
    - qué modelo (.joblib refit en TODO el training: dev + holdout) usar.
    - qué threshold aplicar (el óptimo encontrado por OOF en dev).
    - qué columnas estructuralmente faltantes dropear antes de inferir.

Salida:
    notebooks/submission.csv
con columnas EventId, RankOrder, Class.
RankOrder = rank ascendente por proba (1 = más background-like, n = más signal-like).
Class = 's' / 'b' según el threshold del jet.

Uso:
    python notebooks/submit.py
    python notebooks/submit.py --output ./mi_submission.csv
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
TEST_PATH = REPO_ROOT / "data" / "test.csv"
RESULTS_DIR = SCRIPT_DIR / "resultados_por_jet"
CONFIG_PATH = RESULTS_DIR / "submission_config.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "submission.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="ruta de salida del submission.csv")
    parser.add_argument("--test", type=Path, default=TEST_PATH,
                        help="ruta del test set (CSV con EventId)")
    args = parser.parse_args()

    if not CONFIG_PATH.exists():
        print(f"[error] no existe {CONFIG_PATH}. Corré primero experimentos_por_jet.py.")
        sys.exit(1)

    print(f"[data] cargando test: {args.test}")
    df_test = pd.read_csv(args.test, index_col="EventId")
    print(f"[data] X_test={df_test.shape}")

    if "Weight" in df_test.columns:
        df_test = df_test.drop(columns=["Weight"])
    if "Label" in df_test.columns:
        df_test = df_test.drop(columns=["Label"])

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    print(f"[config] {len(config)} jets configurados")

    proba = np.full(len(df_test), np.nan)
    pred_class = np.full(len(df_test), "b", dtype=object)

    cubiertos = 0
    for jet_str, info in config.items():
        jet = int(jet_str)
        # PRI_jet_num solo toma valores {0,1,2,3} en este dataset.
        mask = (df_test["PRI_jet_num"] == jet).to_numpy()
        n_jet = int(mask.sum())
        if n_jet == 0:
            print(f"  jet {jet}: 0 filas — salteo")
            continue

        model_name = info["model_name"]
        thr = float(info["threshold"])
        joblib_rel = info["joblib_path"]
        drops = list(info.get("drops_estructurales", []))
        joblib_path = SCRIPT_DIR / joblib_rel

        print(f"  jet {jet}: {n_jet:>6} filas | {model_name:<18} | "
              f"thr={thr:.3f} | OOF_AMS={info.get('oof_ams', float('nan')):.3f} | "
              f"hold_AMS={info.get('holdout_ams', float('nan')):.3f}")

        if not joblib_path.exists():
            print(f"    [error] no existe {joblib_path}")
            sys.exit(1)

        pipe = joblib.load(joblib_path)
        X_jet = df_test.loc[mask].drop(columns=drops, errors="ignore")
        proba_jet = pipe.predict_proba(X_jet)[:, 1]

        proba[mask] = proba_jet
        pred_class[mask] = np.where(proba_jet >= thr, "s", "b")
        cubiertos += n_jet

    if cubiertos != len(df_test):
        print(f"[warn] {len(df_test) - cubiertos} filas no cubiertas por ningún jet — quedan como 'b' con proba NaN.")
        # Para que el rank funcione, llenar NaN con un valor menor a cualquier proba real.
        proba = np.where(np.isnan(proba), -1.0, proba)

    # RankOrder: 1 = menos signal-like (proba más baja), n = más signal-like.
    rank_order = (np.argsort(np.argsort(proba)) + 1).astype(int)

    submission = pd.DataFrame({
        "EventId": df_test.index,
        "RankOrder": rank_order,
        "Class": pred_class,
    })
    submission.to_csv(args.output, index=False)
    n_s = (submission["Class"] == "s").sum()
    n_b = (submission["Class"] == "b").sum()
    print(f"\n[submit] {args.output}")
    print(f"  filas: {len(submission)} | s={n_s} ({100 * n_s / len(submission):.1f}%) | b={n_b}")


if __name__ == "__main__":
    main()
