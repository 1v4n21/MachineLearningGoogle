import numpy as np  # NumPy trae las funciones de logaritmo (np.log) y de potencia de e (np.exp)

# ------------------------------------------------------------
# RECORDATORIO
#   np.log(x)  → "¿a qué tengo que elevar e (≈ 2,718) para que dé x?"
#   np.exp(n)  → "e elevado a n"  (la operación contraria)
#   Una deshace a la otra: si np.log(x) = n, entonces np.exp(n) = x
# ------------------------------------------------------------

e = np.e  # el número de Euler con todos sus decimales
print(f"e = {e:.5f}")  # 2.71828  (:.5f → mostrar 5 decimales)


# --- Ejemplo 1: log(e) = 1 ---
# ¿A qué elevo e para que dé e? A 1, porque cualquier número elevado a 1 es él mismo.
n = np.log(e)
print(f"log({e:.3f}) = {n:.3f}")  # 1.000
print(f"comprobación: e^{n:.0f} = {np.exp(n):.3f}")  # e^1 = 2.718


# --- Ejemplo 2: log(7,389) = 2 ---
# e² = e × e = 2,718 × 2,718 = 7,389
# Así que para llegar a 7,389 hay que elevar e a 2.
n = np.log(7.389)
print(f"log(7.389) = {n:.3f}")  # 2.000
print(f"comprobación: e^2 = e × e = {e * e:.3f}")  # 7.389


# --- Ejemplo 3: log(20,09) = 3 ---
# e³ = e × e × e = 20,09
n = np.log(20.09)
print(f"log(20.09) = {n:.3f}")  # 3.000
print(f"comprobación: e^3 = e × e × e = {e * e * e:.3f}")  # 20.086


# --- Ejemplo 4: log(1) = 0 ---
# Cualquier número elevado a 0 da 1 (es una regla de las potencias).
# Así que para llegar a 1 hay que elevar e a 0.
n = np.log(1)
print(f"log(1) = {n:.3f}")  # 0.000
print(f"comprobación: e^0 = {np.exp(0):.3f}")  # 1.000


# --- Ejemplo 5: log(0,5) = -0,693 ---
# Un número entre 0 y 1 necesita un exponente NEGATIVO.
# Exponente negativo significa "uno partido por":
#   e^(-0,693) = 1 / e^0,693 = 1 / 2 = 0,5
n = np.log(0.5)
print(f"log(0.5) = {n:.3f}")  # -0.693
print(
    f"comprobación: e^(-0.693) = 1 / e^0.693 = 1 / {np.exp(0.693):.3f} = {np.exp(n):.3f}"
)
#                                                     # 1 / 2.000 = 0.500


# ------------------------------------------------------------
# BONUS: muchos valores de golpe con un bucle
# Fíjate en el patrón: por encima de 1 el log es positivo,
# en 1 es 0, y por debajo de 1 es negativo (y cada vez más).
# ------------------------------------------------------------
print("\n   x        log(x)    comprobación e^log(x)")
for x in [20.09, 7.389, 2.718, 1, 0.5, 0.1, 0.01]:
    n = np.log(x)  # paso de x a su exponente
    vuelta = np.exp(n)  # y del exponente vuelvo a x
    print(f"{x:7.3f}   {n:8.3f}    {vuelta:8.3f}")
