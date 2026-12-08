# Modelo de regresión lineal con un solo atributo:
#
#   y' = b + w * x
#
#   y' -> predicción del modelo (etiqueta PREDICHA). La comilla indica que es
#         una estimación; la etiqueta real se escribe sin comilla (y)
#   b  -> sesgo (bias): punto de partida, el valor de y' cuando x = 0.
#         En el gráfico, la altura donde la recta corta el eje Y
#   w  -> peso (weight): cuánto cambia y' cuando x aumenta en 1.
#         En el gráfico, la pendiente (inclinación) de la recta
#   x  -> atributo (feature): el dato de entrada, aquí el peso del coche
#
# w y b son los PARÁMETROS del modelo: no se ponen a mano, se aprenden
# en el entrenamiento buscando los valores que dan menos pérdida.
# Aquí los fijamos nosotros solo para ver cómo funciona la fórmula.


def predecir(peso_miles_libras, w=-6, b=40):
    """Predice el consumo (millas por galón) a partir del peso del coche.

    peso_miles_libras: peso del coche en miles de libras (3 = 3.000 lb)
    w: peso del modelo. Negativo porque a más peso, menos millas por galón:
       cada 1.000 libras de más, el coche hace 6 millas por galón menos
    b: sesgo del modelo. Valor base al que se le suma el efecto del peso
    """
    return b + w * peso_miles_libras


# Probamos el modelo con coches de distintos pesos
for peso in [2, 3, 4, 5]:
    # peso * 1000 solo sirve para mostrar el peso en libras al imprimir
    print(f"{peso * 1000} lb -> {predecir(peso)} mpg")

# Salida esperada:
#   2000 lb -> 28 mpg
#   3000 lb -> 22 mpg
#   4000 lb -> 16 mpg
#   5000 lb -> 10 mpg
# Cada 1.000 libras de más, la predicción baja 6 (justo el valor de w)
