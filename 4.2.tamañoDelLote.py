import numpy as np

# Datos de entrenamiento: 7 coches
x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])  # peso (miles de libras)
y = np.array([18, 15, 18, 16, 15, 14, 24])  # consumo real (mpg)

w, b = 0.0, 0.0
learning_rate = 0.01  # Tasa de aprendizaje: tamaño de cada paso cuesta abajo
tamano_lote = 2  # prueba 1 (SGD), 2-3 (minilote) o 7 (lote completo)

rng = np.random.default_rng(
    seed=42
)  # generador aleatorio (semilla fija para repetir resultados)

for iteracion in range(1, 11):
    # 1. Elegimos AL AZAR qué coches forman el lote de esta iteración
    indices = rng.choice(len(x), size=tamano_lote, replace=False)
    x_lote, y_lote = x[indices], y[indices]

    # 2. Gradientes calculados SOLO con los coches del lote (una estimación)
    pred_lote = w * x_lote + b
    dw = np.mean((pred_lote - y_lote) * 2 * x_lote)
    db = np.mean((pred_lote - y_lote) * 2)

    # 3. Actualizamos w y b con esa estimación
    w -= learning_rate * dw
    b -= learning_rate * db

    # 4. Para ver el progreso, medimos la pérdida con TODOS los coches
    perdida_total = np.mean((w * x + b - y) ** 2)
    print(f"Iter {iteracion:2}: lote={indices}  pérdida total={perdida_total:.2f}")
