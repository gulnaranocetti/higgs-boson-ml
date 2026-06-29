from comet_ml import Experiment
from comet.config import PROJECT_NAME, initialize_comet
from comet.tracker import get_next_version
from comet.evaluator import run_opik_evaluation
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from data.HiggsBosonCompetition_AMSMetric_rev1 import AMSMetric
from sklearn.metrics import roc_curve  # Import necesario para el punto 4

### PRELIMINARES
import pandas as pd
# ... (tus otros imports)

def load_data():
    # Aquí cargas tus CSVs que bajaste de Kaggle
    df = pd.read_csv("data/training.csv")
    # ... tu lógica para separar X, y, y weights ...
    return X_train, X_val, y_train, y_val, w_train, w_val

if __name__ == "__main__":
    X_train, X_val, y_train, y_val, w_train, w_val = load_data()

    # 1. Preparar nombres y Comet
    initialize_comet()
    model_type = "XGBoost"
    v = get_next_version(model_type)
    full_name = f"{model_type}-v{v}"

    # 2. Iniciar experimento de Comet (Tracker)
    exp = Experiment(project_name=PROJECT_NAME)
    exp.set_name(full_name)

    # --- PUNTO 3: ETIQUETAS DE FASE ---
    es_fase_tuning = False  # Cambiar a True cuando estés en fine-tuning
    if es_fase_tuning:
        exp.add_tag("fine-tuning")
    else:
        exp.add_tag("model-selection")

    # 3. Definir Pipeline y Preprocesamiento
    params = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1}
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', XGBClassifier(**params))
    ])

    # 4. Entrenar
    pipeline.fit(X_train, y_train)

    # 5. Evaluar AMS
    y_pred = pipeline.predict(X_val)
    # También obtenemos probabilidades para la curva ROC
    y_probs = pipeline.predict_proba(X_val)[:, 1] 
    ams_score = AMSMetric(y_val, y_pred)

    # 6. REGISTRAR TODO EN COMET
    exp.log_parameters(params)
    exp.log_parameter("preprocessing", "StandardScaler")
    exp.log_metric("AMS", ams_score)
    exp.log_model(model_type, "model.pkl")

    # --- PUNTO 4: CURVA ROC --- (Adicional a AMS para evaluación)
    fpr, tpr, thresholds = roc_curve(y_val, y_probs)
    exp.log_curve("roc_curve", x=fpr, y=tpr)

    # 7. ENVIAR A OPIK PARA INSPECCIÓN FILA POR FILA
    run_opik_evaluation(pipeline, "higgs-val-subset", X_val[:50], y_val[:50], full_name)

    print(f"✅ Experimento {full_name} finalizado. AMS: {ams_score:.4f}")
    exp.end()