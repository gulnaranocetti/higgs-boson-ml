from comet_ml import API
from config import WORKSPACE, PROJECT_NAME

def get_next_version(model_name):
    """Consulta la API de Comet para ver qué versión sigue."""
    api = API()
    try:
        experiments = api.get_experiments(WORKSPACE, PROJECT_NAME)
        versions = [
            int(exp.get_name().split("-v")[-1]) 
            for exp in experiments 
            if exp.get_name() and f"{model_name}-v" in exp.get_name()
        ]
        return max(versions) + 1 if versions else 1
    except:
        return 1