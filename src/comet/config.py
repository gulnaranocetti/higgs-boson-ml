import opik

# Configuración global
WORKSPACE = "kaggle-higgs-boson-2026"
PROJECT_NAME = "taa_higgs-boson-challenge"
OPIK_PROJECT = "taa_higgs-evaluations"

def initialize_comet():
    # Configura tanto el tracker normal como Opik
    opik.configure(project_name=OPIK_PROJECT)