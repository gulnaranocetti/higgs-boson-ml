from pathlib import Path
import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
csv_path = repo_root / "comparacion_modelos_ult" / "comparacion_modelos.csv"

df = pd.read_csv(csv_path).sort_values("ams_oof", ascending=False)

# Para ver el ranking
print(df[["pipeline", "modelo", "ams_oof", "best_threshold"]].to_string(index=False))
print()

# Hiperparametros del modelo que quieras (cambiar pipeline/modelo)
fila = df[(df["pipeline"] == "pipe_log_drop_corr") & (df["modelo"] == "xgboost")].iloc[0]
best_params = eval(fila["best_params"], {"np": np, "nan": float("nan")})

print(f"=== {fila['pipeline']} + {fila['modelo']} ===")
print(f"AMS OOF:        {fila['ams_oof']:.4f}")
print(f"Best threshold: {fila['best_threshold']:.3f}")
print("Hiperparametros buscados (best):")
for k, v in best_params.items():
    print(f"  {k} = {v}")
