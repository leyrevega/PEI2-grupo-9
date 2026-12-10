"""
main.py
=======
FICHERO 5/5: punto de entrada. Solo une las piezas y las ejecuta.

Orden:  datos.py -> matematicas.py -> fisica.py -> gui.py
Se ejecuta con:  python main.py   (los 5 ficheros en la misma carpeta)
"""

import fisica
import gui


def main():
    # 1) Resolver el problema físico (usa datos.py y matematicas.py)
    resultados = fisica.resolver_apartado1()

    # 2) Mostrar los resultados por consola, con interpretación física
    fisica.imprimir_resultados(resultados)

    # 3) Dibujar las gráficas
    gui.mostrar_apartado1(resultados, fisica.texto_resultado(resultados))


# Solo se ejecuta si lanzas este fichero directamente (no si lo importan)
if __name__ == "__main__":
    main()
