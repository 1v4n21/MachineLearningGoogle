# Parámetros del modelo (aprendidos en el entrenamiento)
w = -4.6  # peso: cada 1.000 libras de más, 4,6 millas por galón menos
b = 34  # sesgo: altura donde la recta corta el eje Y

# Datos del coche
x = 2.37  # peso del coche en miles de libras (≈ 1.075 kg)
y = 24  # consumo REAL en millas por galón (≈ 10,2 km/l)

# 1. Predicción del modelo: y' = b + w * x
y_pred = b + w * x
print("Predicción:", round(y_pred, 1))  # 23.1 millas por galón (≈ 9,8 km/l)

# 2. Error: diferencia entre lo real y lo predicho
error = y - y_pred
print("Error:", round(error, 1))  # 0.9 -> el modelo se queda corto

# 3. Pérdida L2 de este único ejemplo: el error al cuadrado
perdida_l2 = error**2
print("Pérdida L2:", round(perdida_l2, 2))  # 0.81
