import numpy as np

# Datos de entrenamiento del curso: 7 coches
x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])  # peso (miles de libras)
y = np.array([18, 15, 18, 16, 15, 14, 24])  # consumo real (mpg)

# Parámetros iniciales: el modelo empieza "sin saber nada"
w = 0.0
b = 0.0

# Tasa de aprendizaje: tamaño de cada paso cuesta abajo
learning_rate = 0.01

for iteracion in range(1, 7):
    # 1. Predicciones del modelo para todos los coches: y' = w*x + b
    pred = w * x + b

    # 2. Pérdida (ECM): media de los errores al cuadrado
    perdida = np.mean((pred - y) ** 2)

    # 3. Derivadas: hacia dónde y cuánto sube la pérdida al mover w y b
    #    Negativas -> conviene SUBIR el parámetro; positivas -> BAJARLO
    dw = np.mean((pred - y) * 2 * x)  # derivada respecto al peso
    db = np.mean((pred - y) * 2)  # derivada respecto al sesgo

    print(
        f"Iter {iteracion}: w={w:.2f}  b={b:.2f}  pérdida={perdida:.2f}  "
        f"dw={dw:.2f}  db={db:.2f}"
    )

    # 4. Paso cuesta abajo: en contra de la derivada (de ahí el signo menos)
    w = w - learning_rate * dw
    b = b - learning_rate * db
