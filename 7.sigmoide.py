import numpy as np
import matplotlib.pyplot as plt  # librería para dibujar gráficas


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


# 1. Generar muchos valores de z
#    np.linspace(inicio, fin, cuántos) → 200 números repartidos de -10 a 10
z = np.linspace(-10, 10, 200)

# 2. Calcular la probabilidad de TODOS a la vez (NumPy trabaja con el array entero)
p = sigmoide(z)

# 3. Dibujar: plt.plot une los puntos (z, p) con una línea → aparece la S
plt.plot(z, p, label="a(z)")

# --- Extras para que se entienda mejor ---
plt.axhline(
    0.5, color="gray", linestyle="--", linewidth=0.8
)  # línea horizontal en 0,5 (el umbral)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)  # línea vertical en z = 0
plt.scatter(
    [-1],
    [sigmoide(-1)],
    color="red",
    zorder=3,  # marcamos el punto del ejemplo del spam
    label="spam: z=-1 → 0.27",
)

plt.xlabel("z (log-odds)")  # título del eje X
plt.ylabel("probabilidad")  # título del eje Y
plt.title("Función sigmoide")  # título de la gráfica
plt.ylim(-0.05, 1.05)  # rango del eje Y (un poco de margen por arriba y abajo)
plt.grid(alpha=0.3)  # cuadrícula suave de fondo
plt.legend()  # muestra la leyenda (los "label")
plt.show()  # enseña la gráfica (en Jupyter/Colab sale debajo de la celda)
