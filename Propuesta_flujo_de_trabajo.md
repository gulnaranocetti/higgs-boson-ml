# Propuesta de flujo de trabajo:
4 fases:
1. Preprocessing 

	Modulos genéricos y funcionales para ser utilizados por cualquier modelo 

2. Model Evaluation

3. Fine-tune Hyperparameters

4. Testear Modelo y realizar informe
- Con el modelo elegido, crear un informe detallado con los apartados que son indicados para la consigna y el libro


**Observaciones:**

- Para la fase (1), utilizar clases con nombres y firmas entendibles que puedan ser utilizadas para distintos modelos a seleccionar

- Para la fase (2):
	- Dividir por ramas cada modelo con el objetivo de no solapar directorios y en caso de que ocurra un error poder debuggearlo facilmente (o bien error de preprocessing, o bien error de la fase actual)
	- Utilizar prototipo definido para trackear desempeño de cada modelo


- Para la fase (3):
	- Utilizar prototipo definido para trackear desempeño de los modelos evaluados respecto a sus parametros tuneados en Comet

