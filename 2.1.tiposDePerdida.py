import numpy as np

# Datos de ejemplo: consumo real de 3 coches y lo que predijo el modelo
real = np.array([20, 25, 30])  # y  -> valores reales (etiquetas)
pred = np.array([22, 24, 36])  # y' -> valores predichos por el modelo

# Error de cada ejemplo: cuánto se ha equivocado el modelo en cada coche
errores = real - pred  # [-2, 1, -6]

# --- Familia L1: quita el signo con el VALOR ABSOLUTO ---

# Pérdida L1: suma de los errores en valor absoluto
# |−2| + |1| + |−6| = 2 + 1 + 6 = 9
print("L1  :", np.sum(np.abs(errores)))

# MAE (error absoluto medio): la media de los errores en valor absoluto
# 9 / 3 = 3 -> "de media, el modelo falla por 3 millas por galón"
# Trata todos los errores por igual, así que aguanta mejor los datos atípicos
print("MAE :", np.mean(np.abs(errores)))

# --- Familia L2: quita el signo ELEVANDO AL CUADRADO ---

# Pérdida L2: suma de los errores al cuadrado
# (−2)² + 1² + (−6)² = 4 + 1 + 36 = 41
# Los errores grandes pesan mucho más (un 6 se convierte en 36)
print("L2  :", np.sum(errores**2))

# ECM / MSE (error cuadrático medio): la media de los errores al cuadrado
# 41 / 3 ≈ 13.67 -> está en "unidades al cuadrado", así que no se lee directamente
# Es la pérdida más usada para ENTRENAR modelos de regresión lineal
print("ECM :", np.mean(errores**2))

# RECM / RMSE (raíz del error cuadrático medio): raíz cuadrada del ECM
# √13.67 ≈ 3.70 -> vuelve a las unidades originales (millas por galón)
# Sale mayor que el MAE porque arrastra el castigo extra a los errores grandes
print("RECM:", np.sqrt(np.mean(errores**2)))
