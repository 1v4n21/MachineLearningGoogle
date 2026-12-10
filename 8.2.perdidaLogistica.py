import numpy as np

# Etiquetas reales (y) y predicciones del modelo (y') de los 3 correos
y = np.array([1, 0, 1])  # 1 = spam, 0 = no spam
y_pred = np.array([0.9, 0.2, 0.4])  # salida de la sigmoide para cada correo


def log_loss(y, y_pred):
    # Evitamos log(0), que daría -infinito:
    # recortamos las predicciones a un rango seguro [0.0000001, 0.9999999]
    eps = 1e-7
    y_pred = np.clip(y_pred, eps, 1 - eps)

    # Fórmula del curso, aplicada a todos los ejemplos a la vez:
    #   si y=1 → solo cuenta  -log(y_pred)
    #   si y=0 → solo cuenta  -log(1 - y_pred)
    perdidas = -y * np.log(y_pred) - (1 - y) * np.log(1 - y_pred)

    return perdidas  # pérdida de cada ejemplo por separado


perdidas = log_loss(y, y_pred)
print(perdidas)  # [0.105 0.223 0.916]  (aprox.)
print(perdidas.sum())  # 1.244 → la Σ de la fórmula del curso
print(perdidas.mean())  # 0.415 → la versión media, la más usada en la práctica
