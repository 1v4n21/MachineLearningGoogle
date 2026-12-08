"""
Regresión lineal entrenada con descenso de gradiente por MINILOTES y ÉPOCAS.

Modelo:   y' = w * x + b
  x  -> peso del coche (miles de libras)
  y' -> consumo predicho (millas por galón)
  w  -> peso del modelo (pendiente de la recta)
  b  -> sesgo del modelo (donde la recta corta el eje Y)

Pérdida:  ECM (error cuadrático medio)
"""

import numpy as np

# =============================================================================
# 1. DATOS DE ENTRENAMIENTO (los 7 coches del ML Crash Course)
# =============================================================================
x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])  # atributo: peso (miles de lb)
y = np.array([18, 15, 18, 16, 15, 14, 24])  # etiqueta: consumo real (mpg)
num_ejemplos = len(x)

# =============================================================================
# 2. HIPERPARÁMETROS (los eliges tú ANTES de entrenar)
# =============================================================================
learning_rate = 0.02  # tamaño de cada paso cuesta abajo
tamano_lote = 2  # cuántos coches se usan para calcular cada paso
num_epocas = 2000  # máximo de vueltas completas a los datos

# Parada temprana (early stopping): si la pérdida no mejora al menos
# 'mejora_minima' durante 'paciencia' épocas seguidas, paramos.
paciencia = 50
mejora_minima = 0.0001

mostrar_cada = 100  # cada cuántas épocas imprimimos el progreso

# =============================================================================
# 3. PARÁMETROS DEL MODELO (los aprende el entrenamiento)
# =============================================================================
w = 0.0
b = 0.0


# =============================================================================
# 4. FUNCIONES AUXILIARES
# =============================================================================
def predecir(x, w, b):
    """Predicción del modelo: y' = w * x + b."""
    return w * x + b


def calcular_ecm(x, y, w, b):
    """Pérdida ECM: media de los errores al cuadrado."""
    errores = predecir(x, w, b) - y
    return np.mean(errores**2)


def calcular_gradientes(x_lote, y_lote, w, b):
    """Derivadas del ECM respecto a w y b, usando SOLO los ejemplos del lote.

    Negativa -> conviene SUBIR el parámetro.
    Positiva -> conviene BAJARLO.
    """
    errores = predecir(x_lote, w, b) - y_lote
    dw = np.mean(errores * 2 * x_lote)  # derivada respecto al peso
    db = np.mean(errores * 2)  # derivada respecto al sesgo
    return dw, db


# =============================================================================
# 5. BUCLE DE ENTRENAMIENTO
# =============================================================================
rng = np.random.default_rng(
    seed=42
)  # semilla fija: mismos resultados en cada ejecución

iteraciones_por_epoca = int(np.ceil(num_ejemplos / tamano_lote))
print(
    f"{num_ejemplos} ejemplos | lote de {tamano_lote} | "
    f"{iteraciones_por_epoca} iteraciones (actualizaciones) por época\n"
)

historial_perdida = []  # pérdida al final de cada época (para la curva de pérdida)
mejor_perdida = np.inf
epocas_sin_mejorar = 0
actualizaciones = 0

for epoca in range(1, num_epocas + 1):
    # --- 5.1 Barajamos el orden de los ejemplos al empezar cada época ---
    orden = rng.permutation(num_ejemplos)

    # --- 5.2 Recorremos los datos en minilotes, sin repetir ejemplos ---
    for inicio in range(0, num_ejemplos, tamano_lote):
        indices = orden[
            inicio : inicio + tamano_lote
        ]  # el último lote puede ser más pequeño
        x_lote = x[indices]
        y_lote = y[indices]

        # Gradientes estimados con este minilote
        dw, db = calcular_gradientes(x_lote, y_lote, w, b)

        # Paso cuesta abajo: en contra de la derivada
        w -= learning_rate * dw
        b -= learning_rate * db
        actualizaciones += 1

    # --- 5.3 Al final de la época medimos la pérdida con TODOS los datos ---
    perdida = calcular_ecm(x, y, w, b)
    historial_perdida.append(perdida)

    if epoca == 1 or epoca % mostrar_cada == 0:
        print(f"Época {epoca:5}: w={w:7.3f}  b={b:7.3f}  pérdida={perdida:8.3f}")

    # --- 5.4 Parada temprana: ¿ha mejorado lo suficiente? ---
    if perdida < mejor_perdida - mejora_minima:
        mejor_perdida = perdida
        mejor_w, mejor_b, mejor_epoca = w, b, epoca  # guardamos el mejor modelo visto
        epocas_sin_mejorar = 0
    else:
        epocas_sin_mejorar += 1

    if epocas_sin_mejorar >= paciencia:
        print(
            f"\nParada temprana en la época {epoca}: "
            f"{paciencia} épocas seguidas sin mejorar. El modelo ha CONVERGIDO."
        )
        break

# =============================================================================
# 6. RESULTADOS
# =============================================================================
# Con minilotes hay ruido: la última época no tiene por qué ser la mejor.
# Nos quedamos con el MEJOR modelo que vimos durante el entrenamiento.
w, b = mejor_w, mejor_b

print("\n--- Modelo final (el mejor visto) ---")
print(f"w (peso)  = {w:.3f}")
print(f"b (sesgo) = {b:.3f}")
print(f"Pérdida (ECM) = {mejor_perdida:.3f}  (en la época {mejor_epoca})")
print(f"Épocas usadas = {epoca} | Actualizaciones de w y b = {actualizaciones}")

print("\n--- Predicciones vs. realidad ---")
for peso, real in zip(x, y):
    print(
        f"{peso * 1000:5.0f} lb -> predicho {predecir(peso, w, b):5.1f} mpg | real {real} mpg"
    )

# =============================================================================
# 7. CURVA DE PÉRDIDA (opcional: necesita matplotlib -> uv add matplotlib)
# =============================================================================
try:
    import matplotlib.pyplot as plt  # type: ignore[reportMissingModuleSource]

    plt.plot(range(1, len(historial_perdida) + 1), historial_perdida)
    plt.xlabel("Época")
    plt.ylabel("Pérdida (ECM)")
    plt.title("Curva de pérdida")
    plt.yscale("log")  # escala logarítmica para ver bien el principio y el final
    plt.grid(True)
    plt.show()
except ImportError:
    print("\n(Instala matplotlib para ver la curva de pérdida: uv add matplotlib)")
