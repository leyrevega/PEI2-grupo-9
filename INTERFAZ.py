"""Dashboard que conecta los cálculos de physics.py con los dibujos de gui.py."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

import datos
import physics
import gui


def dibujar_sistema(ax, res, estado):
    sistema = res["sistema"]
    gui.dibujar_sistema(
        ax, sistema["b"], sistema["x"], physics.texto_resultado(sistema)
    )


def dibujar_regresion(ax, res, estado):
    gui.dibujar_regresion(
        ax, datos.t, datos.P_rx, res["regresion"], t_max=float(datos.t[-1])
    )


def dibujar_densidad(ax, res, estado):
    gui.dibujar_densidad(ax, datos.t, res["densidad"])


def dibujar_altitud_critica(ax, res, estado):
    gui.dibujar_altitud_critica(
        ax, datos.t, datos.h, estado["h_crit"]
    )


def dibujar_velocidad_aceleracion(ax, res, estado):
    gui.dibujar_velocidad_aceleracion(ax, res["cinematica"])


def dibujar_volumen(ax, res, estado):
    gui.dibujar_volumen(ax, res["volumen"])


DIBUJOS = {
    "Calibración de la Antena": dibujar_sistema,
    "Modelo de Atenuación de Señal": dibujar_regresion,
    "Perfil de Densidad Atmosférica": dibujar_densidad,
    "Altitud Crítica": dibujar_altitud_critica,
    "Cinemática del Satélite": dibujar_velocidad_aceleracion,
    "Telemetría de Datos Transmitidos": dibujar_volumen,
}


def calcular_resultados():
    t_min = np.asarray(datos.t, dtype=float)
    h_km = np.asarray(datos.h, dtype=float)
    potencia = np.asarray(datos.P_rx, dtype=float)

    sistema = physics.resolver_apartado1(A=datos.A_cal, b=datos.b_cal)
    regresion = physics.analizar_atenuacion(t_min, potencia)
    densidad = physics.analizar_densidad(h_km, datos.h_tab, datos.rho_tab)

    velocidad, aceleracion = physics.calcular_cinematica(t_min, h_km)
    cinematica = {
        "t": t_min,
        "velocidad": velocidad,
        "aceleracion": aceleracion,
        "v_exacta": physics.velocidad_exacta(t_min),
        "a_exacta": physics.aceleracion_exacta(t_min),
        "err_deriv_max": physics.errores_derivada(t_min, h_km),
        "err_deriv_tiempo": physics.errores_derivada_en_el_tiempo(t_min, h_km),
        "err_aceleracion": physics.error_aceleracion(t_min, h_km),
        "mejor_deriv": physics.mejor_metodo(
            physics.errores_derivada(t_min, h_km)
        ),
        "mejor_integral": physics.mejor_metodo(
            physics.errores_integral(t_min, h_km)
        ),
        "err_integral": physics.errores_integral(t_min, h_km),
        "explicacion_deriv": physics.EXPLICACION_DERIVADA,
        "explicacion_integral": physics.EXPLICACION_INTEGRAL,
    }

    tasa = physics.tasa_bits(potencia)
    volumen = {
        "volumenes": physics.volumen_por_metodo(t_min, tasa),
        "volumen_final": physics.calcular_volumen(t_min, potencia),
    }

    return {
        "sistema": sistema,
        "regresion": regresion,
        "densidad": densidad,
        "cinematica": cinematica,
        "volumen": volumen,
    }


def actualizar(fig, ax, res, estado, etiqueta):
    for extra in estado["extras"]:
        extra.remove()
    estado["extras"] = []

    ax.clear()
    estado["activo"] = etiqueta
    estado["ax_slider"].set_visible(etiqueta == "Altitud Crítica")
    DIBUJOS[etiqueta](ax, res, estado)
    estado["extras"] = [
        extra
        for extra in fig.axes
        if extra not in (ax, estado["ax_radio"], estado["ax_slider"])
    ]
    fig.canvas.draw_idle()


def main():
    res = calcular_resultados()
    estado = {
        "h_crit": 375.0,
        "activo": "Altitud Crítica",
        "extras": [],
    }

    fig = plt.figure(figsize=(13, 7))
    fig.suptitle("Dashboard Starlink: análisis orbital y de telecomunicaciones")
    ax = fig.add_axes([0.30, 0.29, 0.61, 0.61])

    ax_radio = fig.add_axes([0.02, 0.36, 0.22, 0.42])
    ax_radio.set_title("Apartado")
    radio = RadioButtons(ax_radio, list(DIBUJOS.keys()))
    etiquetas_menu = [
        "Calibración de la Antena",
        "Modelo de Atenuación\nde Señal",
        "Perfil de Densidad\nAtmosférica",
        "Altitud Crítica",
        "Cinemática del Satélite",
        "Telemetría de Datos\nTransmitidos",
    ]
    for label, texto in zip(radio.labels, etiquetas_menu):
        label.set_text(texto)
        label.set_fontsize(8)
    etiqueta_por_texto = {
        texto: etiqueta
        for etiqueta, texto in zip(DIBUJOS, etiquetas_menu)
    }

    ax_slider = fig.add_axes([0.35, 0.10, 0.50, 0.035])
    slider = Slider(
        ax_slider, "Altitud crítica [km]", 300, 450, valinit=375, valstep=1
    )
    ax_slider.set_visible(False)
    estado["ax_radio"] = ax_radio
    estado["ax_slider"] = ax_slider

    def al_elegir(texto):
        actualizar(fig, ax, res, estado, etiqueta_por_texto[texto])

    def al_mover_slider(valor):
        estado["h_crit"] = valor
        if estado["activo"] == "Altitud Crítica":
            actualizar(fig, ax, res, estado, estado["activo"])

    radio.on_clicked(al_elegir)
    slider.on_changed(al_mover_slider)

    actualizar(fig, ax, res, estado, estado["activo"])
    plt.show()


if __name__ == "__main__":
    main()
