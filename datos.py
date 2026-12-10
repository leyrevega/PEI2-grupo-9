os.py
========
FICHERO 1/5: datos de partida del enunciado (Starlink).

Aquí NO hay cálculos: solo los datos de telemetría simulados y las
matrices de calibración. Así el resto de ficheros los importan desde un
único sitio y, si el profesor cambia un dato, se cambia solo aquí.
"""

import numpy as np

# Semilla para reproducibilidad: fija el punto de partida del generador
# pseudoaleatorio, de modo que el ruido de P_rx sea SIEMPRE el mismo en
# cada ejecución (nuestros resultados coinciden con los del corrector).
np.random.seed(42)

# Tiempo de la misión [min]
t = np.linspace(0, 120, 1000)

# Altitud registrada por telemetría [km] (con ligeras oscilaciones)
h = 250 + 1.2 * t + 5 * np.sin(0.1 * t)

# Potencia de señal recibida en la estación terrestre (Gateway) [dBm]
P_rx = -40 - 0.15 * t + 1.5 * np.random.randn(1000)

# Datos atmosféricos tabulados de la U.S. Standard Atmosphere
h_tab = np.array([200, 300, 400, 500, 600])                       # Altitud [km]
rho_tab = np.array([2.789e-10, 1.95e-11, 2.82e-12, 5.21e-13, 1.13e-13])  # [kg/m^3]

# Matriz de acoplamiento de la antena phased-array y retardos medidos
A_cal = np.array([[1.20, 0.30, 0.10],
                  [0.20, 1.05, 0.20],
                  [0.10, 0.15, 1.10]])
b_cal = np.array([15.2, 12.5, 14.8])

# El enunciado NO indica la unidad del retardo. Se usa "ns" como supuesto
# razonable para retardos de propagación en una antena; confirmadlo con el
# profesor y cambiadlo aquí si hace falta (se usa en las gráficas y textos).
UNIDAD_RETARDO = "ns"




#APARTADO 2 Y 3

"""Datos de telemetría simulada de Starlink (apartados 2 y 3)."""
import numpy as np

# Semilla para reproducibilidad (la misma que da el enunciado)
np.random.seed(42)

# Tiempo de la misión [min]
t = np.linspace(0, 120, 1000)

# Altitud registrada por telemetría [km] (con ligeras oscilaciones)
h = 250 + 1.2 * t + 5 * np.sin(0.1 * t)

# Potencia de señal recibida en la estación terrestre (Gateway) [dBm]
P_rx = -40 - 0.15 * t + 1.5 * np.random.randn(1000)

# Datos atmosféricos tabulados (U.S. Standard Atmosphere)
h_tab = np.array([200, 300, 400, 500, 600])                              # [km]
rho_tab = np.array([2.789e-10, 1.95e-11, 2.82e-12, 5.21e-13, 1.13e-13])  # [kg/m^3]



# APARTADO 4


#APARTADO 5 Y 6

