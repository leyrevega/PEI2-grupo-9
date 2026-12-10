import numpy as np

import datos
import mathstarlink as mat


def resolver_apartado1(A=datos.A_cal, b=datos.b_cal):
    x = mat.resolver_lu(A, b)
    residuo = np.linalg.norm(A @ x - b, np.inf)
    return {
        "x": x,
        "b": b,
        "residuo": residuo,
        "exceso_pct": 100.0 * (b - x) / x,
        "cond": np.linalg.cond(A),
    }


def texto_resultado(res, unidad=datos.UNIDAD_RETARDO):
    x = res["x"]
    return (
        f"Retardos reales [{unidad}]\n"
        f"x1 = {x[0]:.2f}\n"
        f"x2 = {x[1]:.2f}\n"
        f"x3 = {x[2]:.2f}\n"
        f"Residuo |A·x - b| = {res['residuo']:.1e}"
    )


def imprimir_resultados(res, unidad=datos.UNIDAD_RETARDO):
    x = res["x"]
    print("=" * 66)
    print("APARTADO 1 - Calibración de la antena")
    print("=" * 66)
    print(f"Retardos medidos  b = {np.round(res['b'], 2)} {unidad}")
    print(f"Retardos reales   x = {np.round(x, 2)} {unidad}")
    print(f"Residuo = {res['residuo']:.2e}")
    print(f"Condición de A = {res['cond']:.2f}")


def analizar_atenuacion(t, P_rx):
    t = np.asarray(t, dtype=float)
    P_rx = np.asarray(P_rx, dtype=float)
    m, c = mat.my_regression(t, P_rx)
    P_ajustada = m * t + c
    residuos = P_rx - P_ajustada
    ss_res = np.sum(residuos ** 2)
    ss_tot = np.sum((P_rx - np.mean(P_rx)) ** 2)
    r2 = 1 - ss_res / ss_tot
    duracion = t[-1] - t[0]
    perdida_total_db = m * duracion
    return {
        "m": m,
        "c": c,
        "r2": r2,
        "sigma": np.std(residuos, ddof=2),
        "duracion": duracion,
        "perdida_total_db": perdida_total_db,
        "factor_potencia": 10 ** (perdida_total_db / 10),
        "P_ajustada": P_ajustada,
    }


def interpretar_resultado(res):
    return (
        f"La señal se degrada a {abs(res['m']):.3f} dBm/min: "
        f"en {res['duracion']:.0f} min pierde "
        f"{abs(res['perdida_total_db']):.1f} dB. "
        f"R² = {res['r2']:.3f}."
    )


def analizar_densidad(h, h_tab, rho_tab):
    rho_t = mat.interpolar_densidad_log(h, h_tab, rho_tab)
    rho_lineal = np.interp(h, h_tab, rho_tab)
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
    return (
        f"La densidad cae de {res['rho_inicial']:.2e} a "
        f"{res['rho_final']:.2e} kg/m³ (factor ~{res['factor_caida']:.0f}). "
        f"La interpolación lineal difiere hasta "
        f"{res['error_lineal_max'] * 100:.0f} %."
    )


def calcular_altitud_critica(tiempo, altitud, altitud_critica):
    return mat.buscar_cruce(tiempo, altitud, altitud_critica)


def integral_numpy(t, y):
    return np.trapezoid(y, t) if hasattr(np, "trapezoid") else np.trapz(y, t)


def derivada_numpy(t, y):
    return np.gradient(y, t, edge_order=2)


def velocidad_exacta(t_min):
    return (1.2 + 0.5 * np.cos(0.1 * t_min)) * 1000.0 / 60.0


def aceleracion_exacta(t_min):
    return -0.05 * np.sin(0.1 * t_min) * 1000.0 / 3600.0


def tasa_bits(potencia_dbm):
    potencia_dbm = np.asarray(potencia_dbm, dtype=float)
    return 10.0 * 10.0 ** ((potencia_dbm + 60.0) / 20.0)


def calcular_cinematica(t_min, h_km):
    t_s = t_min * 60.0
    h_m = h_km * 1.0e3
    v = mat.myderivada_centrada(t_s, h_m)
    a = mat.myderivada_centrada(t_s, v)
    return np.asarray(v), np.asarray(a)


def calcular_volumen(t_min, potencia_dbm):
    R = tasa_bits(potencia_dbm)
    return mat.myintegral_trapecio(t_min, R) / 1000.0


METODOS_DERIVADA = {
    "Centrada": mat.myderivada_centrada,
    "Adelantada": mat.myderivada_adelantada,
    "Retardada": mat.myderivada_retardada,
    "NumPy (gradient)": derivada_numpy,
}


def velocidades_por_metodo(t_min, h_km):
    t_s = t_min * 60.0
    h_m = h_km * 1.0e3
    return {nombre: f(t_s, h_m) for nombre, f in METODOS_DERIVADA.items()}


def errores_derivada(t_min, h_km):
    v_ref = velocidad_exacta(t_min)
    return {
        nombre: np.max(np.abs(np.asarray(v) - v_ref))
        for nombre, v in velocidades_por_metodo(t_min, h_km).items()
    }


def errores_derivada_en_el_tiempo(t_min, h_km):
    v_ref = velocidad_exacta(t_min)
    return {
        nombre: np.maximum(np.abs(np.asarray(v) - v_ref), 1e-12)
        for nombre, v in velocidades_por_metodo(t_min, h_km).items()
    }


def aceleracion(t_min, h_km):
    return calcular_cinematica(t_min, h_km)[1]


def error_aceleracion(t_min, h_km):
    return np.max(np.abs(aceleracion(t_min, h_km) - aceleracion_exacta(t_min)))


METODOS_INTEGRAL = {
    "Trapecio": mat.myintegral_trapecio,
    "Simpson": mat.myintegral_simpson,
    "NumPy (trapezoid)": integral_numpy,
}


def errores_integral(t_min, h_km):
    t_s = t_min * 60.0
    v_ref = velocidad_exacta(t_min)
    altitud_ganada = (h_km[-1] - h_km[0]) * 1.0e3
    return {
        nombre: abs(f(t_s, v_ref) - altitud_ganada)
        for nombre, f in METODOS_INTEGRAL.items()
    }


def volumen_por_metodo(t_min, R_mb_min):
    R_mb_min = np.asarray(R_mb_min)
    return {
        nombre: f(t_min, R_mb_min) / 1000.0
        for nombre, f in METODOS_INTEGRAL.items()
    }


def mejor_metodo(errores):
    menor = min(errores.values())
    return next(nombre for nombre, error in errores.items()
                if error <= menor * (1 + 1e-6))


EXPLICACION_DERIVADA = (
    "La diferencia centrada es de orden 2 y la adelantada y retardada "
    "son de orden 1."
)

EXPLICACION_INTEGRAL = (
    "Simpson es el método más preciso para curvas suaves; con datos ruidosos "
    "los tres métodos pueden diferir muy poco."
)
