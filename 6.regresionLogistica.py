import numpy as np  # NumPy: librería de cálculo numérico; incluye la función exponencial


def sigmoide(z):
    """
    Convierte cualquier número z (el "log-odds" que sale de la parte lineal
    del modelo) en una probabilidad entre 0 y 1.

    Fórmula: a(z) = 1 / (1 + e^(-z))
    """
    # np.exp(-z) calcula e^(-z)  → pasos 2 y 3 de la receta (cambiar signo y elevar e)
    # 1 + ...                    → paso 4 (sumar 1; el resultado siempre es > 1)
    # 1 / (...)                  → paso 5 (dividir 1 entre eso; queda entre 0 y 1)
    return 1 / (1 + np.exp(-z))


# --- Pruebas con distintos valores de z ---

print(sigmoide(2))  # z positivo → probabilidad alta:  0.8807...  (≈ 88 %)
print(sigmoide(0))  # z = 0      → justo en el medio:  0.5        (50 %)
print(sigmoide(-1))  # z negativo → probabilidad baja:  0.2689...  (≈ 27 %)


# --- Ejemplo completo: el modelo del spam ---

b = 1  # sesgo (bias)
w1 = 2  # peso de la característica x1
w2 = -1  # peso de la característica x2

x1 = 0  # valor de x1 para este correo
x2 = 2  # valor de x2 para este correo

z = b + w1 * x1 + w2 * x2  # parte lineal (igual que en regresión lineal) → z = -1
p = sigmoide(z)  # la sigmoide convierte z en probabilidad      → p ≈ 0.269

print(f"z = {z}, probabilidad de spam = {p:.3f}")  # :.3f → muestra 3 decimales


# --- Bonus: NumPy aplica la función a un array entero de golpe ---

zs = np.array([-10, -2, 0, 2, 10])
np.set_printoptions(suppress=True, precision=7)
print(sigmoide(zs))  # [0.0000454 0.1192029 0.5       0.8807971 0.9999546]
