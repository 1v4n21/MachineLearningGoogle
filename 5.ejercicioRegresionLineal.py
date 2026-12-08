"""
Regresión lineal con los taxis de Chicago

Ejercicio de programación del Machine Learning Crash Course de Google, comentado paso a paso.

Objetivo: predecir el precio de un viaje en taxi (FARE) a partir de la distancia y la duración del viaje.

Qué vas a practicar:
- Cargar y explorar datos con pandas.
- Elegir buenos atributos con la correlación.
- Crear y entrenar un modelo de regresión lineal con Keras.
- Ver cómo influyen los hiperparámetros (tasa de aprendizaje, tamaño del lote, épocas).
- Comparar el modelo con la fórmula real que usan los taxis.

Índice de pasos:
1. Importar librerías
2. Cargar los datos
3. Elegir las columnas útiles
4. Ver cuántos datos hay
5. Resumen estadístico
6. Preguntas sobre los datos
7. Correlación: ¿qué está relacionado con el precio?
8. Gráfico de relaciones
9. Funciones para crear y entrenar el modelo
10. Experimento 1: un atributo (distancia)
11. Experimento 2: probar hiperparámetros
12. Experimento 3: dos atributos (distancia + duración)
13. (Opcional) Experimento 3: Segundos en vez de minutos
14. Hacer predicciones

Cómo ejecutarlo:
  - Entero:  botón ▶ de VS Code o  python regresion_lineal_taxis.py
  - Por pasos: cada '# %%' es una celda; ponte dentro y pulsa Shift+Enter
             (ventana interactiva de Jupyter, como en un notebook).
"""


# %% PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
# PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
# Cargamos las herramientas que vamos a usar:
#
# - NumPy y pandas: cálculos con números y tablas de datos.
# - Keras: construir y entrenar el modelo (hace el descenso de gradiente por nosotros).
# - ml_edu: librería de Google hecha para el curso; organiza experimentos y dibuja resultados.
# - plotly y matplotlib: gráficos.
#
# También definimos titulo(), una pequeña función para que cada paso se vea bien separado en la salida.
# ==============================================================================

# --- Datos ---
import numpy as np  # NumPy: cálculos rápidos con números y arrays ("np" es un apodo)
import pandas as pd  # pandas: tablas de datos (DataFrames)

# --- Machine learning ---
import keras  # Keras: construir y entrenar modelos
import ml_edu.experiment  # Librería del curso: organiza los experimentos
import ml_edu.results  # Librería del curso: dibuja los resultados

# --- Visualización ---
import plotly.express as px  # gráficos interactivos (zoom, valores al pasar el ratón)
import matplotlib.pyplot as plt  # gráficos clásicos (los usa ml_edu para las curvas)
from IPython.display import (
    display,
)  # muestra tablas bonitas en notebook; en un .py normal, las imprime

# --- Ajustes para ver las tablas enteras ---
pd.set_option(
    "display.max_columns", None
)  # mostrar TODAS las columnas (por defecto recorta con "...")
pd.set_option(
    "display.width", 200
)  # líneas más anchas para que no parta la tabla en trozos


def titulo(texto):
    """Imprime un encabezado bien visible para separar cada paso en la salida."""
    print("\n" + "=" * 80)
    print(f"  {texto}")
    print("=" * 80)


titulo("PASO 1 · Librerías cargadas")


# %% PASO 2 · CARGAR LOS DATOS
# ==============================================================================
# PASO 2 · CARGAR LOS DATOS
# ==============================================================================
# Descargamos el dataset de viajes en taxi de Chicago y lo convertimos en un DataFrame (una tabla de pandas).
#
# - Cada fila es un viaje.
# - Cada columna es un dato de ese viaje.
#
# head() muestra las 5 primeras filas: un vistazo rápido para ver qué pinta tienen los datos.
# ==============================================================================

titulo("PASO 2 · Cargar los datos")

# read_csv descarga el archivo CSV y lo convierte en una tabla
chicago_taxi_dataset = pd.read_csv(
    "https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv"
)

# Las 5 primeras filas
display(chicago_taxi_dataset.head())


# %% PASO 3 · ELEGIR LAS COLUMNAS ÚTILES
# ==============================================================================
# PASO 3 · ELEGIR LAS COLUMNAS ÚTILES
# ==============================================================================
# El dataset trae muchas columnas. Nos quedamos solo con las que nos interesan:
#
# | Columna | Qué es |
# | TRIP_MILES | Distancia del viaje (millas) |
# | TRIP_SECONDS | Duración del viaje (segundos) |
# | FARE | Precio del viaje → lo que queremos predecir (la etiqueta) |
# | COMPANY | Empresa de taxis |
# | PAYMENT_TYPE | Forma de pago |
# | TIP_RATE | Porcentaje de propina |
#
# .loc[filas, columnas] selecciona una parte de la tabla: : significa *todas las filas*.
# ==============================================================================

titulo("PASO 3 · Elegir las columnas útiles")

training_df = chicago_taxi_dataset.loc[
    :,  # todas las filas
    (
        "TRIP_MILES",
        "TRIP_SECONDS",
        "FARE",
        "COMPANY",
        "PAYMENT_TYPE",
        "TIP_RATE",
    ),  # solo estas columnas
]
# "training_df" = los datos de ENTRENAMIENTO (df = DataFrame)

print("Columnas elegidas:", list(training_df.columns))


# %% PASO 4 · VER CUÁNTOS DATOS HAY
# ==============================================================================
# PASO 4 · VER CUÁNTOS DATOS HAY
# ==============================================================================
# Contamos los viajes y miramos las primeras filas de nuestra tabla.
#
# Si son muchas filas, pandas enseña el principio y el final con ... en medio.
# ==============================================================================

titulo("PASO 4 · Ver cuántos datos hay")

# len(training_df.index) -> número de filas (viajes)
print(f"Número total de viajes: {len(training_df.index)}\n")

# Las 200 primeras filas
display(training_df.head(200))


# %% PASO 5 · RESUMEN ESTADÍSTICO
# ==============================================================================
# PASO 5 · RESUMEN ESTADÍSTICO
# ==============================================================================
# describe() es la herramienta más útil para explorar datos: resume cada columna en una sola tabla. Con include="all" incluye también las columnas de texto.
#
# | Fila | Qué significa |
# | count | Cuántos valores hay (si es menor que el total de filas, faltan datos) |
# | unique | Cuántos valores distintos (solo texto) |
# | top / freq | El valor que más se repite y cuántas veces (solo texto) |
# | mean | Media |
# | std | Desviación estándar: cuánto se dispersan los valores |
# | min / max | Mínimo y máximo |
# | 25% / 50% / 75% | Percentiles (el 50 % es la mediana) |
# ==============================================================================

titulo("PASO 5 · Resumen estadístico")

display(training_df.describe(include="all"))


# %% PASO 6 · PREGUNTAS SOBRE LOS DATOS
# ==============================================================================
# PASO 6 · PREGUNTAS SOBRE LOS DATOS
# ==============================================================================
# Respondemos con código a las preguntas del ejercicio:
#
# | Pregunta | Código | Qué hace |
# | Precio máximo | .max() | El valor más alto de la columna |
# | Distancia media | .mean() | La media de la columna |
# | Nº de empresas | .nunique() | Cuántos valores distintos hay |
# | Pago más frecuente | .value_counts().idxmax() | Cuenta cada valor y devuelve el que más sale |
# | ¿Faltan datos? | .isnull().sum().sum() | Cuenta las celdas vacías de toda la tabla |
#
# Respuestas esperadas: 159,25 $ · 8,2895 millas · 31 empresas · Credit Card · No.
# ==============================================================================

titulo("PASO 6 · Preguntas sobre los datos")

# ¿Cuál es el precio máximo?  -> el valor más alto de la columna FARE
max_fare = training_df["FARE"].max()
print(f"Precio máximo:               ${max_fare:.2f}")  # :.2f -> 2 decimales

# ¿Cuál es la distancia media?  -> la media de TRIP_MILES
mean_distance = training_df["TRIP_MILES"].mean()
print(f"Distancia media:             {mean_distance:.4f} millas")

# ¿Cuántas empresas de taxis hay?  -> nº de valores DISTINTOS en COMPANY
num_unique_companies = training_df["COMPANY"].nunique()
print(f"Número de empresas:          {num_unique_companies}")

# ¿Cuál es la forma de pago más frecuente?
#   value_counts() -> cuenta cuántas veces sale cada forma de pago
#   idxmax()       -> devuelve la que más sale
most_freq_payment_type = training_df["PAYMENT_TYPE"].value_counts().idxmax()
print(f"Forma de pago más frecuente: {most_freq_payment_type}")

# ¿Falta algún dato?
#   isnull()   -> marca con True cada celda vacía
#   1er sum()  -> celdas vacías por columna
#   2º  sum()  -> total de celdas vacías de la tabla
missing_values = training_df.isnull().sum().sum()
print(f"¿Faltan datos?:              {'No' if missing_values == 0 else 'Sí'}")


# %% PASO 7 · CORRELACIÓN: ¿QUÉ ESTÁ RELACIONADO CON EL PRECIO?
# ==============================================================================
# PASO 7 · CORRELACIÓN: ¿QUÉ ESTÁ RELACIONADO CON EL PRECIO?
# ==============================================================================
# La correlación mide cuánto se mueven juntas dos columnas. Es un número entre -1 y 1:
#
# - 1 → cuando una sube, la otra también (relación perfecta).
# - 0 → no tienen relación (al menos lineal).
# - -1 → cuando una sube, la otra baja.
#
# Para predecir FARE buscamos atributos con correlación alta (cerca de 1 o -1). numeric_only=True ignora las columnas de texto.
#
# Respuestas:
# - Más relacionada con el precio: TRIP_MILES (cuanto más lejos, más caro). TRIP_SECONDS también lo está bastante.
# - Menos relacionada: TIP_RATE (la propina casi no tiene que ver con el precio).
# ==============================================================================

titulo("PASO 7 · Correlación entre columnas")

display(training_df.corr(numeric_only=True))

print("\nMás relacionada con FARE:  TRIP_MILES (y también TRIP_SECONDS)")
print("Menos relacionada con FARE: TIP_RATE")


# %% PASO 8 · GRÁFICO DE RELACIONES
# ==============================================================================
# PASO 8 · GRÁFICO DE RELACIONES
# ==============================================================================
# scatter_matrix dibuja una cuadrícula de gráficos de puntos: cada columna contra cada otra.
#
# Así vemos con los ojos lo que dijo la correlación: FARE frente a TRIP_MILES debería parecerse a una línea ascendente, buena señal para una regresión lineal.
#
# NOTA: En un .py normal, fig.show() abre el gráfico en el navegador. Ojo: print(fig) no dibuja nada, solo imprime su descripción interna.
# ==============================================================================

titulo("PASO 8 · Gráfico de relaciones")

fig = px.scatter_matrix(training_df, dimensions=["FARE", "TRIP_MILES", "TRIP_SECONDS"])
fig.show()


# %% PASO 9 · FUNCIONES PARA CREAR Y ENTRENAR EL MODELO
# ==============================================================================
# PASO 9 · FUNCIONES PARA CREAR Y ENTRENAR EL MODELO
# ==============================================================================
# Aquí solo definimos funciones: todavía no se entrena nada.
#
# create_model crea la regresión lineal: una sola neurona (Dense(units=1)) que calcula
#
# FARE' = b + w_1 x_1 + w_2 x_2 + ...
#
# y la configura con:
# - optimizer → cómo se ajustan w y b. RMSprop es una variante del descenso de gradiente que adapta el tamaño del paso.
# - loss → qué se minimiza: el ECM (error cuadrático medio).
# - metrics → valores extra para vigilar, como el RMSE (el error en dólares).
#
# train_model llama a fit(), que hace todo lo que programaste a mano en minilotes_epocas.py: barajar, partir en minilotes, predecir, calcular la pérdida y los gradientes y actualizar w y b, época tras época.
#
# mostrar_modelo (añadida) imprime la fórmula que ha aprendido el modelo y su RMSE final.
# ==============================================================================

titulo("PASO 9 · Definir las funciones del modelo")


def create_model(
    settings: ml_edu.experiment.ExperimentSettings,  # hiperparámetros y atributos a usar
    metrics: list[keras.metrics.Metric],  # métricas a vigilar (p. ej. RMSE)
) -> keras.Model:  # "->" = lo que devuelve: un modelo de Keras
    """Crea y compila un modelo de regresión lineal (una sola neurona)."""

    # 1) ENTRADAS: una por cada atributo (p. ej. "TRIP_MILES"). shape=(1,) -> un número por viaje.
    inputs = {
        name: keras.Input(shape=(1,), name=name) for name in settings.input_features
    }

    # 2) JUNTAR todas las entradas en un solo vector [x1, x2, ...]
    concatenated_inputs = keras.layers.Concatenate()(list(inputs.values()))

    # 3) LA REGRESIÓN LINEAL: una neurona -> y' = b + w1*x1 + w2*x2 + ...
    #    Keras crea los pesos (w) y el sesgo (b) y los aprende al entrenar.
    outputs = keras.layers.Dense(units=1)(concatenated_inputs)

    # 4) Montar el modelo: de las entradas a la salida
    model = keras.Model(inputs=inputs, outputs=outputs)

    # 5) Dejarlo listo para entrenar
    model.compile(
        optimizer=keras.optimizers.RMSprop(
            learning_rate=settings.learning_rate
        ),  # CÓMO ajustar w y b
        loss="mean_squared_error",  # QUÉ minimizar: el ECM
        metrics=metrics,  # qué vigilar
    )
    return model


def train_model(
    experiment_name: str,  # nombre del experimento
    model: keras.Model,  # modelo creado con create_model()
    dataset: pd.DataFrame,  # tabla de datos
    label_name: str,  # columna a predecir ("FARE")
    settings: ml_edu.experiment.ExperimentSettings,  # hiperparámetros
) -> ml_edu.experiment.Experiment:
    """Entrena el modelo y devuelve un 'experimento' con todos los resultados."""

    # ATRIBUTOS (x): {nombre: columna como array de NumPy}
    features = {name: dataset[name].values for name in settings.input_features}
    # ETIQUETA (y): los precios reales
    label = dataset[label_name].values

    # ENTRENAR: minilotes de 'batch_size' viajes durante 'number_epochs' épocas.
    # Devuelve 'history': la pérdida y las métricas de cada época.
    history = model.fit(
        x=features,
        y=label,
        batch_size=settings.batch_size,
        epochs=settings.number_epochs,
    )

    # Empaquetar resultados para poder dibujarlos y compararlos
    return ml_edu.experiment.Experiment(
        name=experiment_name,
        settings=settings,
        model=model,
        epochs=history.epoch,  # [0, 1, 2, ...]
        metrics_history=pd.DataFrame(history.history),  # pérdida y RMSE de cada época
    )


def mostrar_modelo(experiment):
    """Muestra la fórmula aprendida (pesos y sesgo) y el RMSE final de un experimento."""
    # La regresión lineal es la ÚLTIMA capa del modelo. get_weights() -> [pesos, sesgo]
    pesos, sesgo = experiment.model.layers[-1].get_weights()
    nombres = experiment.settings.input_features

    # pesos es una matriz [fila = atributo][columna = neurona]
    terminos = " + ".join(
        f"{pesos[i][0]:.3f} * {nombre}" for i, nombre in enumerate(nombres)
    )
    rmse_final = experiment.metrics_history["rmse"].iloc[-1]  # RMSE de la última época

    print(f"\nModelo aprendido:  FARE = {terminos} + {sesgo[0]:.3f}")
    print(f"RMSE final:        {rmse_final:.4f} $  (error típico por viaje)")


print("Funciones definidas: create_model, train_model, mostrar_modelo")


# %% PASO 10 · EXPERIMENTO 1: UN ATRIBUTO (DISTANCIA)
# ==============================================================================
# PASO 10 · EXPERIMENTO 1: UN ATRIBUTO (DISTANCIA)
# ==============================================================================
# Entrenamos el primer modelo usando solo la distancia:
#
# FARE' = b + w * TRIP_MILES
#
# Hiperparámetros (los eliges tú antes de entrenar):
# - learning_rate=0.001 → tamaño de cada paso cuesta abajo.
# - number_epochs=20 → 20 vueltas completas a los datos.
# - batch_size=50 → 50 viajes por actualización (~31.700 / 50 = 634 lotes por época, los 634/634 de la salida).
#
# Al terminar verás:
# - La fórmula aprendida: b ≈ bajada de bandera y w ≈ precio por milla.
# - La curva de aprendizaje (RMSE por época).
# - La recta aprendida sobre los datos.
#
# Respuestas:
# - ¿Cuántas épocas hasta converger? → unas 5: ahí la curva deja de bajar con fuerza (si eres estricto, del todo plana hacia la 8).
# - ¿Se ajusta bien a los datos? → bastante bien: la recta pasa por el centro de la nube de puntos.
# ==============================================================================

titulo("PASO 10 · Experimento 1: un atributo (distancia)")

# --- Hiperparámetros ---
settings_1 = ml_edu.experiment.ExperimentSettings(
    learning_rate=0.001,
    number_epochs=20,
    batch_size=50,
    input_features=["TRIP_MILES"],  # solo la distancia
)

# --- Métrica a vigilar: RMSE = error en dólares ---
metrics = [keras.metrics.RootMeanSquaredError(name="rmse")]

# --- Crear y entrenar ---
model_1 = create_model(settings_1, metrics)
experiment_1 = train_model("one_feature", model_1, training_df, "FARE", settings_1)

# --- Qué ha aprendido ---
mostrar_modelo(experiment_1)

# --- Gráficos ---
ml_edu.results.plot_experiment_metrics(experiment_1, ["rmse"])  # curva de aprendizaje
plt.show()
ml_edu.results.plot_model_predictions(
    experiment_1, training_df, "FARE"
)  # recta sobre los datos


# %% PASO 11 · EXPERIMENTO 2: PROBAR HIPERPARÁMETROS
# ==============================================================================
# PASO 11 · EXPERIMENTO 2: PROBAR HIPERPARÁMETROS
# ==============================================================================
# Repetimos el entrenamiento cambiando los hiperparámetros para ver su efecto. Elige el experimento cambiando EXPERIMENTO (1, 2 o 3) y ejecuta:
#
# | Nº | Cambio | Qué deberías ver |
# | 1 | Tasa de aprendizaje alta (1.0) | La curva da saltos y no converge: los pasos son tan grandes que se pasa de largo el mínimo. La recta no se ajusta a los datos. |
# | 2 | Tasa de aprendizaje baja (0.0001) | La curva baja muy despacio: en 20 épocas no llega a converger. Con muchas más épocas acabaría llegando. |
# | 3 | Lote grande (500) | Cada época va más rápida, pero hay 10 veces menos actualizaciones (64 en vez de 634 por época), así que tampoco converge en 20 épocas. |
#
# Lección: no cuenta solo el número de épocas, sino cuántas veces se actualizan w y b y de qué tamaño es cada paso.
# ==============================================================================

titulo("PASO 11 · Experimento 2: probar hiperparámetros")

# >>> ELIGE AQUÍ EL EXPERIMENTO: 1, 2 o 3 <<<
EXPERIMENTO = 3

CONFIGURACIONES = {
    1: {"learning_rate": 1.0, "batch_size": 50, "desc": "tasa de aprendizaje ALTA"},
    2: {"learning_rate": 0.0001, "batch_size": 50, "desc": "tasa de aprendizaje BAJA"},
    3: {"learning_rate": 0.001, "batch_size": 500, "desc": "lote GRANDE"},
}
cfg = CONFIGURACIONES[EXPERIMENTO]
print(
    f"Experimento {EXPERIMENTO}: {cfg['desc']} "
    f"(learning_rate={cfg['learning_rate']}, batch_size={cfg['batch_size']})"
)

settings_2 = ml_edu.experiment.ExperimentSettings(
    learning_rate=cfg["learning_rate"],
    number_epochs=20,
    batch_size=cfg["batch_size"],
    input_features=["TRIP_MILES"],
)

# Modelo NUEVO: empieza de cero, sin lo aprendido en el experimento 1
model_2 = create_model(settings_2, metrics)
experiment_2 = train_model(
    "one_feature_hyper", model_2, training_df, "FARE", settings_2
)

mostrar_modelo(experiment_2)

# Compara estas gráficas con las del experimento 1
ml_edu.results.plot_experiment_metrics(experiment_2, ["rmse"])
plt.show()
ml_edu.results.plot_model_predictions(experiment_2, training_df, "FARE")


# %% PASO 12 · EXPERIMENTO 3: DOS ATRIBUTOS (DISTANCIA + DURACIÓN)
# ==============================================================================
# PASO 12 · EXPERIMENTO 3: DOS ATRIBUTOS (DISTANCIA + DURACIÓN)
# ==============================================================================
# Ahora el modelo usa distancia y duración:
#
# FARE' = b + w_1 * TRIP_MILES + w_2 * TRIP_MINUTES
#
# Primero creamos TRIP_MINUTES dividiendo los segundos entre 60 (ingeniería de atributos). Así queda en una escala parecida a las millas (media ~22 frente a ~8,3), mientras que los segundos (media ~1.320) serían demasiado grandes.
#
# La gracia de este experimento: el ejercicio nos da la fórmula real de los taxis de Chicago (un pasajero, pago en efectivo):
#
# FARE = 2.25 * millas + 0.12 * minutos + 3.25
#
# - 2.25 → precio por milla (debería parecerse a w1)
# - 0.12 → precio por minuto (debería parecerse a w2)
# - 3.25 → bajada de bandera (debería parecerse a b)
#
# El modelo nunca ha visto esta fórmula: solo viajes con su precio. Si sus números se parecen, ha deducido por sí solo cómo cobran los taxis.
#
# Respuestas:
# - ¿Es mejor con dos atributos? → compara el RMSE final: si baja (p. ej. de 3,75 $ a 3,48 $), acierta unos 0,27 $ más por viaje.
# - ¿Importa usar segundos en vez de minutos? → sí: con escalas muy distintas, el entrenamiento es más lento e inestable (ver paso 13).
# - ¿Se parece a la fórmula real? → debería quedar aproximadamente cerca.
# ==============================================================================

titulo("PASO 12 · Experimento 3: dos atributos (distancia + duración)")

# --- Nuevo atributo: duración en MINUTOS ---
training_df["TRIP_MINUTES"] = training_df["TRIP_SECONDS"] / 60

settings_3 = ml_edu.experiment.ExperimentSettings(
    learning_rate=0.001,
    number_epochs=20,
    batch_size=50,
    input_features=["TRIP_MILES", "TRIP_MINUTES"],  # distancia Y duración
)

model_3 = create_model(settings_3, metrics)
experiment_3 = train_model("two_features", model_3, training_df, "FARE", settings_3)

# --- Comparar con la fórmula REAL de los taxis de Chicago ---
mostrar_modelo(experiment_3)
print("Fórmula REAL:      FARE = 2.250 * TRIP_MILES + 0.120 * TRIP_MINUTES + 3.250")

# --- Gráficos ---
ml_edu.results.plot_experiment_metrics(experiment_3, ["rmse"])
plt.show()
ml_edu.results.plot_model_predictions(experiment_3, training_df, "FARE")

# --- Comparar experimento 1 (solo distancia) con el 3 (distancia + duración) ---
ml_edu.results.compare_experiment(
    [experiment_1, experiment_3], ["rmse"], training_df, training_df["FARE"].values
)
plt.show()


# %% PASO 13 · (OPCIONAL) SEGUNDOS EN VEZ DE MINUTOS
# ==============================================================================
# PASO 13 · (OPCIONAL) SEGUNDOS EN VEZ DE MINUTOS
# ==============================================================================
# Mismo modelo que el experimento 3, pero con TRIP_SECONDS en lugar de TRIP_MINUTES, para ver en directo el problema de las escalas.
#
# En cada paso, los pesos se mueven más o menos lo mismo (~0,001). Pero el efecto en la predicción depende del tamaño del atributo:
# - Minutos (~22): 0,001 × 22 ≈ 0,02 $ → ajuste fino.
# - Segundos (~1.320): 0,001 × 1.320 ≈ 1,3 $ → ajuste brusco: el modelo rebota.
#
# Qué deberías ver: una curva más irregular y un RMSE algo peor. Ojo: aquí el peso de la duración es por segundo (en la fórmula real serían 0,12 / 60 = 0,002).
#
# Pon EJECUTAR_PASO_13 = False si quieres saltártelo.
# ==============================================================================

titulo("PASO 13 · (Opcional) Segundos en vez de minutos")

EJECUTAR_PASO_13 = True

if EJECUTAR_PASO_13:
    settings_4 = ml_edu.experiment.ExperimentSettings(
        learning_rate=0.001,
        number_epochs=20,
        batch_size=50,
        input_features=["TRIP_MILES", "TRIP_SECONDS"],  # segundos en vez de minutos
    )
    model_4 = create_model(settings_4, metrics)
    experiment_4 = train_model(
        "two_features_seconds", model_4, training_df, "FARE", settings_4
    )

    mostrar_modelo(experiment_4)
    print("Fórmula REAL:      FARE = 2.250 * TRIP_MILES + 0.002 * TRIP_SECONDS + 3.250")

    # Minutos (experimento 3) frente a segundos (experimento 4)
    ml_edu.results.compare_experiment(
        [experiment_3, experiment_4], ["rmse"], training_df, training_df["FARE"].values
    )
    plt.show()
else:
    print("Paso 13 omitido.")


# %% PASO 14 · HACER PREDICCIONES
# ==============================================================================
# PASO 14 · HACER PREDICCIONES
# ==============================================================================
# Ponemos a prueba el modelo del experimento 3: cogemos 50 viajes al azar, predecimos su precio y lo comparamos con el real.
#
# En la tabla, L1_LOSS es el error de cada viaje en dólares: |real − predicho|.
#
# Al final calculamos el MAE (error medio) y la mediana del error. Si la media es bastante mayor que la mediana, es que unos pocos viajes atípicos (tarifas fijas, descuentos, errores en los datos...) la arrastran hacia arriba.
#
# Respuesta: en general el modelo predice bastante bien: la mayoría de errores son pequeños, con algún atípico.
#
# NOTA: Estos viajes salen de los mismos datos de entrenamiento: es como examinarte con las preguntas que estudiaste. Lo correcto es probar con datos nuevos; lo verás en el módulo de *generalización y sobreajuste*.
# ==============================================================================

titulo("PASO 14 · Hacer predicciones")


def format_currency(x):
    """Convierte un número en texto de dinero: 12.3456 -> "$12.35"."""
    return f"${x:.2f}"


def build_batch(df, batch_size):
    """Coge 'batch_size' viajes AL AZAR y los renumera como 0, 1, 2, ..."""
    batch = df.sample(
        n=batch_size
    ).copy()  # filas al azar (copia, sin tocar el original)
    batch.set_index(
        np.arange(batch_size), inplace=True
    )  # renumerar filas: 0..batch_size-1
    return batch


def predict_fare(model, df, features, label, batch_size=50):
    """Predice el precio de 'batch_size' viajes al azar y lo compara con el real."""
    batch = build_batch(df, batch_size)

    # Predecir todo el lote de una vez (NO entrena: solo usa los w y b ya aprendidos)
    predicted_values = model.predict_on_batch(
        x={name: batch[name].values for name in features}
    )

    # Columnas de la tabla de resultados
    data = {
        "PREDICTED_FARE": [],  # precio predicho
        "OBSERVED_FARE": [],  # precio real
        "L1_LOSS": [],  # error: |real - predicho|
        features[0]: [],  # TRIP_MILES
        features[1]: [],  # TRIP_MINUTES
    }

    for i in range(batch_size):
        predicted = predicted_values[i][0]  # matriz de 50 filas x 1 columna -> [i][0]
        observed = batch.at[i, label]  # .at[fila, columna] -> una celda concreta
        data["PREDICTED_FARE"].append(format_currency(predicted))
        data["OBSERVED_FARE"].append(format_currency(observed))
        data["L1_LOSS"].append(format_currency(abs(observed - predicted)))
        data[features[0]].append(batch.at[i, features[0]])
        data[features[1]].append(f"{batch.at[i, features[1]]:.2f}")

    return pd.DataFrame(data)


# --- Predecir con el modelo del experimento 3 ---
output = predict_fare(
    experiment_3.model, training_df, experiment_3.settings.input_features, "FARE"
)
display(output)

# --- Resumen numérico del error ---
# L1_LOSS se guardó como texto ("$1.23"): quitamos el "$" y lo pasamos a número
errores = output["L1_LOSS"].str.replace("$", "", regex=False).astype(float)
print(f"\nError medio (MAE):  {errores.mean():.2f} $")
print(f"Mediana del error:  {errores.median():.2f} $")
print(f"Error máximo:       {errores.max():.2f} $")
