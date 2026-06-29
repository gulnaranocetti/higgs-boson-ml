import opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import Equals

def run_opik_evaluation(pipeline, dataset_name, X_test, y_test, exp_name):
    """Sube una muestra a Opik para inspección visual de errores."""
    client = opik.Opik()
    dataset = client.get_or_create_dataset(name=dataset_name)
    
    # Solo subimos una muestra (ej: 50 datos) para no saturar el dashboard
    # pero ver los casos difíciles
    def task(item):
        return {"output": int(pipeline.predict([item["input"]])[0])}

    evaluate(
        dataset=dataset,
        task=task,
        scoring_metrics=[Equals(name="correct_class")],
        scoring_key_mapping={"reference": "expected_output"},
        experiment_name=exp_name
    )