"""
fisica.py
=========
FICHERO 3/5: el problema físico del apartado 1 (calibración de la antena).

Aquí se PLANTEA el problema con los datos de datos.py y se RESUELVE usando
la función de matematicas.py que hemos elegido. No hay gráficas (eso es gui.py).

Problema:  A_cal · x = b_cal
    x      -> retardos REALES de propagación de los 3 sectores (incógnita)
    b_cal  -> retardos APARENTES medidos
    A_cal  -> matriz de interferencia (acoplamiento entre sectores)

------------------------------------------------------------------------
MÉTODO ELEGIDO: factorización LU con pivoteo parcial (resolver_lu)
------------------------------------------------------------------------
Por qué LU y no los otros:

1) Directo frente a iterativo. A_cal es pequeña (3x3), densa y está bien
   condicionada. Un método directo da la solución en un número fijo de
   operaciones y con error de redondeo (~1e-15). Jacobi y Gauss-Seidel solo
   compensan en sistemas enormes y dispersos (miles de incógnitas), y aquí
   darían una solución aproximada (parada por tolerancia).

2) LU frente a Gauss. Cuestan lo mismo (O(n^3)), pero LU separa la parte
   cara (factorizar A) de la barata (resolver para un b). La matriz de
   calibración A_cal es FIJA (es propiedad de la antena); lo que cambia es
   el vector de retardos medidos b cada vez que se mide. Con LU se factoriza
   una vez y cada nuevo b cuesta solo dos sustituciones, O(n^2).

3) Pivoteo parcial. Evita dividir entre pivotes pequeños y mantiene la
   estabilidad numérica, que es lo que hace también np.linalg.solve.

Nota: para ESTE problema todos los métodos darían el mismo resultado; la
elección se justifica por criterio de ingeniería, no porque otros fallen.
"""

import numpy as np

import datos
import mathstarlink as mat


def resolver_apartado1(A=datos.A_cal, b=datos.b_cal):
    """Resuelve A·x = b con LU y comprueba el resultado.

    Devuelve un diccionario con todo lo que necesita la interfaz.
    """
    # --- Método elegido: LU con pivoteo parcial -----------------------------
    x = mat.resolver_lu(A, b)

    # --- Comprobación: A·x debe reproducir b (residuo ~ 0) ------------------
    residuo = np.linalg.norm(A @ x - b, np.inf)

    return {
        "x": x,
        "b": b,
        "residuo": residuo,
        "exceso_pct": 100.0 * (b - x) / x,   # cuánto "infla" el acoplamiento
        "cond": np.linalg.cond(A),           # número de condición de A
    }


def texto_resultado(res, unidad=datos.UNIDAD_RETARDO):
    """Texto corto con el resultado fundamental, para mostrar dentro de la GUI."""
    x = res["x"]
    return (f"Retardos reales [{unidad}]\n"
            f"x1 = {x[0]:.2f}\n"
            f"x2 = {x[1]:.2f}\n"
            f"x3 = {x[2]:.2f}\n"
            f"Residuo |A·x - b| = {res['residuo']:.1e}")


def imprimir_resultados(res, unidad=datos.UNIDAD_RETARDO):
    """Imprime resultados con unidades y una frase de interpretación física."""
    x, b = res["x"], res["b"]
    print("=" * 66)
    print("APARTADO 1 - Calibración de la antena phased-array (A·x = b)")
    print("=" * 66)
    print("Método: factorización LU con pivoteo parcial")
    print(f"Retardos medidos  b = {np.round(b, 2)} {unidad}")
    print(f"Retardos reales   x = {np.round(x, 2)} {unidad}")
    print(f"Residuo |A·x - b|_inf = {res['residuo']:.2e}  (~0: la solución verifica el sistema)")

    print("\nInterpretación física:")
    print("  El acoplamiento electromagnético entre sectores suma a cada medida")
    print("  una contribución de los otros sectores, por lo que el retardo")
    print("  aparente es MAYOR que el real (todos los coeficientes de A son > 0")
    print("  y cada fila suma más de 1). Exceso de la medida sobre el valor real:")
    for i, exceso in enumerate(res["exceso_pct"], start=1):
        print(f"    sector {i}: +{exceso:.0f} %")
    print("  Orden de magnitud: x tiene el mismo orden que b (~10), sin")
    print(f"  amplificaciones raras. cond(A) = {res['cond']:.2f}: problema bien")
    print("  condicionado, los errores de medida no se amplifican de forma")
    print("  apreciable.")







    #APARTADO 2 Y 3


"""Parte física de los apartados 2 y 3 (Starlink)."""
import numpy as np
from mathstarlink import my_regression, interpolar_densidad_log

# ---------------------------------------------------------------------------
# ELECCIÓN DEL MÉTODO (apartado 2): my_regression (y no np.polyfit/lstsq).
#  1) El modelo P_rx = m*t + c es una recta: la solución de mínimos cuadrados
#     tiene fórmula cerrada y exacta, no hace falta un método más pesado.
#  2) Problema pequeño y bien condicionado (t entre 0 y 120 min, 1000 puntos,
#     y además se centran los datos): no hay ventaja numérica real en usar
#     numpy. Ambos dan el mismo resultado hasta ~1e-12.
#  3) Controlamos cada paso (medias, residuos), que luego reutilizamos para
#     R² y la desviación de los residuos, y podemos explicarlo en la defensa.
#  4) No perdemos fiabilidad: en main.py se contrasta con ajustar_recta (numpy).
# ---------------------------------------------------------------------------


# ------------------------------ APARTADO 2 ---------------------------------
def analizar_atenuacion(t, P_rx):
    """Ajusta P_rx(t) = m*t + c y calcula magnitudes físicas derivadas.

    Unidades: t [min], P_rx [dBm], m [dBm/min], c [dBm].
    """
    t = np.asarray(t, dtype=float)
    P_rx = np.asarray(P_rx, dtype=float)

    m, c = my_regression(t, P_rx)

    P_ajustada = m * t + c
    residuos = P_rx - P_ajustada

    # Calidad del ajuste
    ss_res = np.sum(residuos ** 2)
    ss_tot = np.sum((P_rx - np.mean(P_rx)) ** 2)
    r2 = 1 - ss_res / ss_tot
    sigma = np.std(residuos, ddof=2)  # dispersión del ruido [dB] (2 parámetros)

    # Magnitudes físicas
    duracion = t[-1] - t[0]                           # [min]
    perdida_total_db = m * duracion                   # [dB] (negativa = se pierde señal)
    factor_potencia = 10 ** (perdida_total_db / 10)   # P_final / P_inicial (lineal)

    return {
        "m": m,
        "c": c,
        "r2": r2,
        "sigma": sigma,
        "duracion": duracion,
        "perdida_total_db": perdida_total_db,
        "factor_potencia": factor_potencia,
        "P_ajustada": P_ajustada,
    }


def interpretar_resultado(res):
    """Devuelve una frase con el significado físico del ajuste."""
    # Orden de magnitud: una pérdida de ~18 dB en 2 h supone que la potencia cae
    # a ~1/60, razonable al aumentar la distancia al satélite durante el ascenso
    # (-40 a -58 dBm es un nivel típico de señal recibida en esta simulación).
    return (
        f"La señal se degrada a {abs(res['m']):.3f} dBm/min: en {res['duracion']:.0f} min "
        f"pierde {abs(res['perdida_total_db']):.1f} dB, es decir, la potencia recibida "
        f"queda en ~{res['factor_potencia']:.3f} veces la inicial. "
        f"Con R² = {res['r2']:.3f}, la tendencia lineal explica la mayor parte de la "
        f"variación y el ruido restante ({res['sigma']:.2f} dB) es coherente con el "
        f"ruido de medida de la telemetría."
    )


# ------------------------------ APARTADO 3 ---------------------------------
def analizar_densidad(h, h_tab, rho_tab):
    """Densidad atmosférica rho(t) a lo largo de la misión.

    Interpola en escala log (modelo exponencial) y la compara con la lineal.
    """
    rho_t = interpolar_densidad_log(h, h_tab, rho_tab)
    rho_lineal = np.interp(h, h_tab, rho_tab)  # solo para comparar
    error_lineal_max = np.max(np.abs(rho_lineal - rho_t) / rho_t)

    return {
        "rho_t": rho_t,
        "rho_lineal": rho_lineal,
        "rho_inicial": rho_t[0],
        "rho_final": rho_t[-1],
        "factor_caida": rho_t[0] / rho_t[-1],
        "error_lineal_max": error_lineal_max,
    }


def interpretar_densidad(res):
    """Devuelve una frase con el significado físico de la densidad."""
    # Orden de magnitud: entre 250 y 400 km la densidad está en 1e-11 a 1e-12 kg/m^3,
    # coherente con la atmósfera residual en LEO (casi vacío, pero con drag no nulo).
    return (
        f"La densidad cae de {res['rho_inicial']:.2e} a {res['rho_final']:.2e} kg/m³ "
        f"(un factor ~{res['factor_caida']:.0f}) al subir el satélite, así que el drag "
        f"disminuye rápidamente. Interpolar sin logaritmos daría errores de hasta "
        f"{res['error_lineal_max'] * 100:.0f} % respecto al modelo exponencial."
    )



    #APARTADO 4

# Importamos la funcion que NOSOTRAS hemos programado en mymath.py.
from mathstarlink import buscar_cruce


def calcular_altitud_critica(tiempo, altitud, altitud_critica):
    """Aplica nuestro metodo matematico al problema fisico del satelite."""

    # Calculamos el instante en el que se alcanza el umbral.
    t_critico = buscar_cruce(tiempo, altitud, altitud_critica)

    # Devolvemos el resultado para que la interfaz pueda mostrarlo.
    return t_critico





    #APARTADO 5 Y 6



    # fisica.py  (fichero "Physics")
# ==============================
# Aquí se APLICAN los métodos de mymath.py al problema físico del satélite,
# se comparan contra una referencia exacta y se elige el mejor.
#
# Las funciones reciben los datos como argumentos (no importan los datos
# globales), así encajan con cualquier fichero Main que se los pase.
#
# NumPy se usa solo en las funciones de COMPARACIÓN (referencia exacta,
# errores y versiones de NumPy). Los métodos propios están en mymath.py.

import numpy as np
import mathstarlink as mat


# ---------------------------------------------------------------------------
# Métodos de NumPy, SOLO para comparar con los nuestros (mymath.py)
# ---------------------------------------------------------------------------

def integral_numpy(t, y):
    # Integral con la función propia de NumPy (regla del trapecio).
    # NumPy no trae Simpson (eso es de SciPy). En NumPy 2 la función se llama
    # np.trapezoid; en versiones antiguas, np.trapz.
    trapecio_numpy = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return trapecio_numpy(y, t)


def derivada_numpy(t, y):
    # Derivada con np.gradient: diferencias centrales dentro del array y
    # esquemas unilaterales de 2º orden en los bordes (edge_order=2).
    # Debe dar lo mismo que mat.myderivada_centrada.
    return np.gradient(y, t, edge_order=2)


# ---------------------------------------------------------------------------
# Referencia exacta (la altitud del enunciado se puede derivar a mano)
#   h(t) = 250 + 1.2 t + 5 sin(0.1 t)   [km, t en min]
#   v(t) = 1.2 + 0.5 cos(0.1 t)         [km/min]  ->  *1000/60 = m/s
# ---------------------------------------------------------------------------

def velocidad_exacta(t_min):
    # Velocidad radial exacta [m/s], derivada analítica de la altitud.
    return (1.2 + 0.5 * np.cos(0.1 * t_min)) * 1000.0 / 60.0


def tasa_bits(potencia_dbm):
    # Tasa de datos R(t) = 10 * 10^((P_rx + 60)/20)  [MB/min].
    return [10.0 * 10.0 ** ((p + 60.0) / 20.0) for p in potencia_dbm]


# ---------------------------------------------------------------------------
# RESULTADOS FINALES DE CADA APARTADO (lo que llama Main)
# ---------------------------------------------------------------------------

def calcular_cinematica(t_min, h_km):
    # APARTADO 5 - Cinemática del satélite.
    # Entradas: t_min [min] y h_km [km] (datos de telemetría).
    # Devuelve (v, a):
    #     v = velocidad radial dh/dt     [m/s]
    #     a = aceleración radial d2h/dt2 [m/s^2]
    # Se deriva con diferencias finitas centradas (mymath.myderivada_centrada),
    # primero h -> v y luego v -> a. Los bordes los trata la propia función
    # con fórmulas unilaterales de segundo orden.
    t_s = t_min * 60.0       # min -> s
    h_m = h_km * 1.0e3       # km -> m
    v = mat.myderivada_centrada(t_s, h_m)
    a = mat.myderivada_centrada(t_s, v)
    return v, a


def calcular_volumen(t_min, P_rx_dbm):
    # APARTADO 6 - Volumen total de datos transmitidos.
    # Entradas: t_min [min] y P_rx_dbm [dBm] (potencia recibida).
    # Devuelve V en GIGABYTES: integral de R(t) dt, con la regla del trapecio
    # compuesta (mymath.myintegral_trapecio). R está en MB/min y t en min, así
    # que la integral sale en MB y se divide entre 1000 para pasar a GB.
    R = tasa_bits(P_rx_dbm)
    return mat.myintegral_trapecio(t_min, R) / 1000.0


# ---------------------------------------------------------------------------
# Derivación: comparar los 4 métodos
# ---------------------------------------------------------------------------

METODOS_DERIVADA = {
    "Centrada": mat.myderivada_centrada,
    "Adelantada": mat.myderivada_adelantada,
    "Retardada": mat.myderivada_retardada,
    "NumPy (gradient)": derivada_numpy,
}


def aceleracion_exacta(t_min):
    # Aceleración radial exacta [m/s^2]: derivada analítica de la velocidad.
    return -0.05 * np.sin(0.1 * t_min) * 1000.0 / 3600.0


def aceleracion(t_min, h_km):
    # Aceleración radial a(t) [m/s^2]: segundo resultado de calcular_cinematica.
    return calcular_cinematica(t_min, h_km)[1]


def error_aceleracion(t_min, h_km):
    # Error máximo |a_numérica - a_exacta| [m/s^2].
    return np.max(np.abs(np.asarray(aceleracion(t_min, h_km))
                         - aceleracion_exacta(t_min)))


def velocidades_por_metodo(t_min, h_km):
    # Velocidad radial [m/s] calculada con cada método (dict nombre -> array).
    t_s = t_min * 60.0       # min -> s
    h_m = h_km * 1.0e3       # km -> m
    return {nombre: f(t_s, h_m) for nombre, f in METODOS_DERIVADA.items()}


def errores_derivada(t_min, h_km):
    # Error máximo |v_numérica - v_exacta| [m/s] de cada método.
    v_ref = velocidad_exacta(t_min)
    velocidades = velocidades_por_metodo(t_min, h_km)
    return {nombre: np.max(np.abs(np.asarray(v) - v_ref))
            for nombre, v in velocidades.items()}


def errores_derivada_en_el_tiempo(t_min, h_km):
    # Error |v_numérica - v_exacta| [m/s] en CADA instante, para cada método.
    # Se pone un mínimo de 1e-12 porque en escala logarítmica (la que usa la
    # gráfica) no se puede dibujar un error exactamente cero.
    v_ref = velocidad_exacta(t_min)
    velocidades = velocidades_por_metodo(t_min, h_km)
    return {nombre: np.maximum(np.abs(np.asarray(v) - v_ref), 1e-12)
            for nombre, v in velocidades.items()}


# ---------------------------------------------------------------------------
# Integración: comparar los 3 métodos
# ---------------------------------------------------------------------------

METODOS_INTEGRAL = {
    "Trapecio": mat.myintegral_trapecio,
    "Simpson": mat.myintegral_simpson,
    "NumPy (trapezoid)": integral_numpy,
}


def errores_integral(t_min, h_km):
    # Validación física de la integral: el área bajo la velocidad es la
    # altitud ganada (teorema fundamental del cálculo).
    #     integral de v dt  =  h(final) - h(inicial)
    # Se integra la velocidad exacta [m/s] respecto a t [s] y se compara con
    # la altitud ganada [m]. Devuelve el error absoluto [m] de cada método.
    t_s = t_min * 60.0
    v_ref = velocidad_exacta(t_min)
    altitud_ganada = (h_km[-1] - h_km[0]) * 1.0e3
    return {nombre: abs(f(t_s, v_ref) - altitud_ganada)
            for nombre, f in METODOS_INTEGRAL.items()}


def volumen_por_metodo(t_min, R_mb_min):
    # Volumen total [GB] con cada método, para los datos reales (con ruido).
    return {nombre: f(t_min, R_mb_min) / 1000.0
            for nombre, f in METODOS_INTEGRAL.items()}


# ---------------------------------------------------------------------------
# Elegir el mejor
# ---------------------------------------------------------------------------

def mejor_metodo(errores):
    # Devuelve el nombre del método con menor error.
    # Si varios empatan (diferencia relativa < 1e-6, por redondeo del
    # ordenador), gana el primero del diccionario. Así la centrada y
    # np.gradient, que hacen lo mismo, no se "desempatan" por ruido numérico.
    menor = min(errores.values())
    return next(nombre for nombre, error in errores.items()
                if error <= menor * (1 + 1e-6))


EXPLICACION_DERIVADA = (
    "La diferencia centrada (y np.gradient, que hace lo mismo) es la mejor: "
    "tiene error de orden 2 (dt^2), porque al mirar un punto a cada lado los "
    "errores se compensan. La adelantada y la retardada son de orden 1 (dt): "
    "en realidad estiman la pendiente en medio del intervalo, no en t_i."
)

EXPLICACION_INTEGRAL = (
    "Simpson es la mejor para curvas suaves: ajusta parábolas, con error de "
    "orden 4 (dt^4), frente al orden 2 del trapecio. Con datos ruidosos, como "
    "R(t), que sale de P_rx, la curva no es suave, así que la ventaja de "
    "Simpson desaparece: no hay referencia exacta y los métodos solo difieren "
    "en torno al 0.1 % (con N = 1000: 5.134 GB con trapecio frente a 5.141 GB con Simpson)."
)

