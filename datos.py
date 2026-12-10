import numpy as np


np.random.seed(42)

t = np.linspace(0, 120, 1000)
h = 250 + 1.2 * t + 5 * np.sin(0.1 * t)
P_rx = -40 - 0.15 * t + 1.5 * np.random.randn(1000)

h_tab = np.array([200, 300, 400, 500, 600])
rho_tab = np.array([2.789e-10, 1.95e-11, 2.82e-12, 5.21e-13, 1.13e-13])

A_cal = np.array([
    [1.20, 0.30, 0.10],
    [0.20, 1.05, 0.20],
    [0.10, 0.15, 1.10],
])
b_cal = np.array([15.2, 12.5, 14.8])
UNIDAD_RETARDO = "ns"
