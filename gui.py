"""
gui.py
======
FICHERO 4/5: todo lo gráfico del apartado 1 (matplotlib).

Regla de diseño: estas funciones NO calculan nada. Reciben los resultados
ya calculados por physics.py y solo los dibujan. Cada función recibe un
`ax` (el "lienzo" donde dibujar) en vez de crear su propia figura: así el
dashboard final del grupo (con RadioButtons) puede dibujarlas dentro de su
ventana única, llamando a ax.clear() antes de cada una.
"""

import numpy as np
import matplotlib.pyplot as plt

import datos


def dibujar_sistema(ax, b, x, texto, unidad=datos.UNIDAD_RETARDO):
    """Barras: retardo medido (b) frente a retardo real (x) de cada sector."""
    sectores = np.arange(1, len(b) + 1)          # [1, 2, 3]
    ancho = 0.35                                  # anchura de cada barra

    barras_b = ax.bar(sectores - ancho / 2, b, ancho, label="Medido (aparente)")
    barras_x = ax.bar(sectores + ancho / 2, x, ancho, label="Real (tras calibrar)")
    ax.bar_label(barras_b, fmt="%.1f")            # valor numérico sobre cada barra
    ax.bar_label(barras_x, fmt="%.1f")

    ax.set_xticks(sectores)
    ax.set_xticklabels([f"Sector {i}" for i in sectores])
    ax.set_ylabel(f"Retardo [{unidad}]")
    ax.set_title("Apartado 1: calibración de la antena (A·x = b)")
    ax.set_ylim(0, max(b) * 1.35)                 # hueco arriba para el texto
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    # Resultado numérico anclado en una esquina de la gráfica
    ax.text(0.98, 0.97, texto, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    # Interpretación física dentro de la propia interfaz
    ax.text(0.5, -0.17,
            "El acoplamiento entre sectores hace que el retardo medido supere al real.",
            transform=ax.transAxes, ha="center", fontsize=9, style="italic")


def mostrar_apartado1(res, texto):
    """Ventana de prueba con la gráfica del apartado 1."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    dibujar_sistema(ax, res["b"], res["x"], texto)
    fig.tight_layout()
    plt.show()






#APARTADO 2 Y 3


"""Interfaz gráfica de los apartados 2 y 3 (matplotlib + widgets)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


# ------------------------------ APARTADO 2 ---------------------------------
def dibujar_regresion(ax, t, P_rx, resultado, t_max=None):
    """Dibuja datos + recta de regresión en el eje ax (reutilizable en la
    GUI global del grupo, al cambiar de apartado con los RadioButtons).

    t_max: tiempo hasta el que se usaron datos en el ajuste (None = todos).
    """
    if t_max is None:
        t_max = t[-1]
    usados = t <= t_max  # máscara booleana (sin bucles)

    ax.clear()
    ax.scatter(t[~usados], P_rx[~usados], s=6, color="lightgray",
               label="Datos no usados en el ajuste")
    ax.scatter(t[usados], P_rx[usados], s=6, color="tab:blue", alpha=0.6,
               label="Telemetría $P_{rx}$ (usada)")
    ax.plot(t, resultado["m"] * t + resultado["c"], color="red", linewidth=2,
            label="Recta de regresión")

    ax.set_title("Starlink: modelo de atenuación de señal (regresión lineal)")
    ax.set_xlabel("Tiempo de misión [min]")
    ax.set_ylabel("Potencia recibida $P_{rx}$ [dBm]")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower left")

    texto = (
        f"Tasa de degradación m = {resultado['m']:.4f} dBm/min\n"
        f"Ordenada c = {resultado['c']:.2f} dBm\n"
        f"R² = {resultado['r2']:.3f}\n"
        f"Pérdida total = {resultado['perdida_total_db']:.1f} dB"
    )
    ax.text(0.98, 0.97, texto, transform=ax.transAxes, ha="right", va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))




def lanzar_gui_regresion(t, P_rx, calcular_ajuste, dens):

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    plt.subplots_adjust(bottom=0.22, wspace=0.30)

    ax_slider = fig.add_axes([0.12, 0.07, 0.33, 0.04])

    slider = Slider(
        ax_slider, "Datos usados [min]",
        10, float(t[-1]),
        valinit=float(t[-1]), valstep=1
    )

    def actualizar(_valor):
        mascara = t <= slider.val
        resultado = calcular_ajuste(t[mascara], P_rx[mascara])
        dibujar_regresion(ax, t, P_rx, resultado, t_max=slider.val)
        fig.canvas.draw_idle()

    slider.on_changed(actualizar)
    actualizar(None)

    dibujar_densidad(ax2, t, dens)

    plt.show()




# ------------------------------ APARTADO 3 ---------------------------------
def dibujar_densidad(ax, t, resultado):
    """Dibuja rho(t) [kg/m^3] frente al tiempo, en escala logarítmica."""
    ax.clear()
    ax.semilogy(t, resultado["rho_t"], color="tab:blue", linewidth=2,
                label="Interpolación logarítmica")
    ax.semilogy(t, resultado["rho_lineal"], "--", color="tab:orange",
                label="Interpolación lineal (comparación)")
    ax.set_title("Starlink: densidad atmosférica durante el ascenso")
    ax.set_xlabel("Tiempo de misión [min]")
    ax.set_ylabel("Densidad atmosférica ρ [kg/m³]")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(loc="upper right")
    ax.text(0.03, 0.05,
            f"ρ inicial = {resultado['rho_inicial']:.2e} kg/m³\n"
            f"ρ final = {resultado['rho_final']:.2e} kg/m³",
            transform=ax.transAxes, va="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))




#APARTADO 4



# Matplotlib se usa solo para dibujar la interfaz grafica.
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Esta funcion tambien es nuestra: esta escrita en physics.py.
from physics import calcular_altitud_critica


def dibujar_altitud_critica(ax, tiempo, altitud, altitud_critica):
    """Dibuja la altitud y marca el cruce con el umbral."""

    # Calculamos el tiempo de cruce usando nuestras funciones.
    t_cruce = calcular_altitud_critica(tiempo, altitud, altitud_critica)

    # Dibujamos la altitud del satelite durante la mision.
    ax.plot(tiempo, altitud, label="Altitud h(t)")

    # Dibujamos la linea horizontal del umbral elegido.
    ax.axhline(altitud_critica, linestyle="--", label="Altitud critica")

    # Si existe cruce, dibujamos el punto y mostramos el tiempo.
    if t_cruce is not None:
        ax.plot(t_cruce, altitud_critica, "ro")
        texto = f"Cruce: {t_cruce:.2f} min"
    else:
        # Si no existe cruce, avisamos en la propia grafica.
        texto = "No hay cruce en esta mision"

    ax.set_title("Altitud critica")
    ax.set_xlabel("Tiempo [min]")
    ax.set_ylabel("Altitud [km]")
    ax.legend()

    # Escribimos el resultado dentro de la grafica.
    ax.text(0.05, 0.95, texto, transform=ax.transAxes, va="top")


def crear_interfaz(tiempo, altitud):
    """Crea la ventana con la grafica y el slider."""

    # Creamos la ventana y el eje principal de dibujo.
    fig, ax = plt.subplots()

    # Dejamos espacio abajo para colocar el slider.
    plt.subplots_adjust(bottom=0.25)

    # El enunciado fija 375 km como umbral inicial.
    altitud_inicial = 375

    # Dibujamos por primera vez.
    dibujar_altitud_critica(ax, tiempo, altitud, altitud_inicial)

    # Creamos el espacio donde se coloca el slider.
    eje_slider = plt.axes([0.20, 0.10, 0.60, 0.03])

    # Slider es una herramienta grafica de Matplotlib.
    # No hace ningun calculo numerico: solo recoge el valor elegido.
    slider = Slider(
        eje_slider,
        "Altitud critica [km]",
        300,
        450,
        valinit=altitud_inicial,
        valstep=1
    )

    # Esta funcion se ejecuta cada vez que movemos el slider.
    def al_mover_slider(valor):
        # Borramos el dibujo anterior.
        ax.clear()

        # Volvemos a calcular y dibujar con el nuevo umbral.
        dibujar_altitud_critica(ax, tiempo, altitud, valor)

        # Actualizamos la ventana.
        fig.canvas.draw_idle()

    # Conectamos el movimiento del slider con nuestra funcion.
    slider.on_changed(al_mover_slider)

    # Mostramos la ventana.
    plt.show()





    #APARTADO 5 Y 6



    # gui.py  (fichero "GUI")
# =======================
# Solo DIBUJA. No calcula nada de física ni de matemáticas: recibe los
# resultados ya hechos (un diccionario res) y los pinta.
#
# Ventana interactiva con matplotlib y su módulo widgets:
#   - RadioButtons (izquierda): elegir qué comparación se ve.
#   - Slider (abajo): número de puntos N de la malla de tiempo. Al moverlo se
#     recalcula todo y se ve cómo bajan los errores al tener más puntos.
#   - Cuadro de texto (esquina inferior izquierda): resultado y explicación
#     de la vista activa.
#
# Cada función dibujar_... recibe el eje ax y el diccionario res, dibuja
# en el eje y DEVUELVE el texto que se mostrará en el cuadro de la esquina.

import textwrap
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

ESTILOS = ["-", "--", ":", "-."]      # un estilo de línea por método


# ===========================================================================
# FUNCIONES DE DIBUJO (una por vista)
# ===========================================================================

def dibujar_velocidad_aceleracion(ax, res):
    # Velocidad (eje izquierdo) y aceleración (eje derecho) en la MISMA gráfica.
    # Sus escalas son muy distintas (~20 m/s frente a ~0.01 m/s²), así que se
    # usa un segundo eje vertical (twinx) que comparte el eje del tiempo.
    t = res["t"]
    v = res["velocidad"]
    a = res["aceleracion"]
    ax2 = ax.twinx()

    # Trazo ancho y claro = solución exacta; trazo fino = método numérico
    ax.plot(t, res["v_exacta"], color="tab:blue", lw=5, alpha=0.2)
    ax2.plot(t, res["a_exacta"], color="tab:red", lw=5, alpha=0.2)
    linea_v, = ax.plot(t, v, color="tab:blue", lw=1.6,
                       label="v(t) [m/s]  (eje izquierdo)")
    linea_a, = ax2.plot(t, a, color="tab:red", lw=1.6, ls="--",
                        label="a(t) [m/s²]  (eje derecho)")

    ax.set_xlabel("Tiempo [min]")
    ax.set_ylabel("Velocidad radial [m/s]", color="tab:blue")
    ax2.set_ylabel("Aceleración radial [m/s²]", color="tab:red")
    ax.set_title("Cinemática radial: velocidad y aceleración (dif. centradas)")
    ax.grid(True, alpha=0.3)
    # Margen para que el cuadro de leyenda no tape las curvas
    ax.set_ylim(min(v) - 3, max(v) + 14)
    limite_a = max(abs(x) for x in a) * 2.6
    ax2.set_ylim(-limite_a, limite_a)
    ax.legend(handles=[linea_v, linea_a], loc="upper center", ncol=2)

    v_medio = sum(v) / len(v)
    a_max = max(abs(x) for x in a)
    return (f"v media = {v_medio:.1f} m/s\n"
            f"|a| máxima = {a_max:.4f} m/s²\n"
            f"Error máx. v: {res['err_deriv_max']['Centrada']:.1e} m/s\n"
            f"Error máx. a: {res['err_aceleracion']:.1e} m/s²\n\n"
            + textwrap.fill("Trazo ancho y claro: solución exacta. "
                            "La velocidad oscila alrededor de 20 m/s y la "
                            "aceleración es diminuta, propia de un "
                            "propulsor iónico. Bordes con fórmulas "
                            "unilaterales de 2º orden.", 44))


def dibujar_error_derivada(ax, res):
    # Error de cada método de derivación en cada instante (escala log).
    t = res["t"]
    for (nombre, error), estilo in zip(res["err_deriv_tiempo"].items(), ESTILOS):
        ax.plot(t, error, estilo, lw=1.5, label=nombre)
    ax.set_yscale("log")
    ax.set_xlabel("Tiempo [min]")
    ax.set_ylabel("|v numérica - v exacta| [m/s]")
    ax.set_title("Error de la derivada (escala logarítmica)")
    ax.legend(loc="center right")
    ax.grid(True, which="both", alpha=0.3)
    resumen = "\n".join(f"{nombre}: {error:.1e} m/s"
                        for nombre, error in res["err_deriv_max"].items())
    return (f"Error máximo:\n{resumen}\n\nMejor: {res['mejor_deriv']}\n"
            + textwrap.fill(res["explicacion_deriv"], 44))


def dibujar_error_integral(ax, res):
    # Error de cada método de integración (barras, escala log).
    nombres = list(res["err_integral"].keys())
    # Mínimo de 1e-12 para poder dibujar en escala logarítmica
    errores = [max(valor, 1e-12) for valor in res["err_integral"].values()]
    posiciones = list(range(len(nombres)))
    ax.bar(posiciones, errores, color=["tab:blue", "tab:green", "tab:orange"])
    ax.set_yscale("log")
    ax.set_ylim(min(errores) / 10, max(errores) * 10)
    ax.set_xticks(posiciones)
    ax.set_xticklabels(nombres)
    ax.set_ylabel("Error en la altitud ganada [m]")
    ax.set_title("Integración: error de cada método (escala logarítmica)")
    for x, valor in zip(posiciones, errores):
        ax.text(x, valor * 1.4, f"{valor:.1e}", ha="center")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    return (f"Mejor: {res['mejor_integral']}\n"
            + textwrap.fill(res["explicacion_integral"], 44))


def dibujar_volumen(ax, res):
    # Volumen total de datos transmitido, calculado con cada método.
    nombres = list(res["volumenes"].keys())
    valores = list(res["volumenes"].values())
    posiciones = list(range(len(nombres)))
    ax.bar(posiciones, valores, color=["tab:blue", "tab:green", "tab:orange"])
    ax.set_xticks(posiciones)
    ax.set_xticklabels(nombres)
    ax.set_ylabel("Volumen total V [GB]")
    ax.set_title("Datos transmitidos: V = integral de R(t) dt")
    ax.set_ylim(0, max(valores) * 1.25)
    for x, valor in zip(posiciones, valores):
        ax.text(x, valor * 1.02, f"{valor:.4f} GB", ha="center")
    diferencia = (max(valores) - min(valores)) / min(valores) * 100
    return (f"Total de datos: V = {res['volumen_final']:.2f} GB\n"
            f"Los tres métodos dan ≈ {valores[0]:.2f} GB.\n"
            f"Diferencia entre el mayor y el menor: {diferencia:.2f} %\n\n"
            + textwrap.fill("R(t) sale de P_rx, que tiene ruido: la curva no "
                            "es suave y Simpson pierde su ventaja.", 44))


# Diccionario: texto del RadioButton -> función que dibuja esa vista
VISTAS = {
    "Velocidad y aceleración": dibujar_velocidad_aceleracion,
    "Error de la derivada": dibujar_error_derivada,
    "Error de la integral": dibujar_error_integral,
    "Volumen de datos": dibujar_volumen,
}


# ===========================================================================
# VENTANA INTERACTIVA
# ===========================================================================

def crear_dashboard(calcular_resultados, n_inicial=1000):
    # Construye la ventana y conecta los controles. Devuelve un diccionario
    # con las piezas (útil para probar el programa sin abrir la ventana).
    #
    # calcular_resultados es una función que recibe N (nº de puntos) y
    # devuelve el diccionario de resultados; la proporciona Main.
    estado = {"res": calcular_resultados(n_inicial),
              "vista": list(VISTAS.keys())[0]}

    fig = plt.figure(figsize=(13, 7))
    fig.suptitle("Derivación e integración numéricas: Starlink",
                 fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.32, 0.22, 0.57, 0.68])

    # Panel de control: RadioButtons
    ax_radio = fig.add_axes([0.02, 0.60, 0.24, 0.30])
    ax_radio.set_title("Vista", fontsize=10)
    radio = RadioButtons(ax_radio, list(VISTAS.keys()))

    # Slider: número de puntos de la malla
    ax_slider = fig.add_axes([0.40, 0.08, 0.50, 0.03])
    slider = Slider(ax_slider, "Nº de puntos N", 50, 2000,
                    valinit=n_inicial, valstep=1)

    # Cuadro de texto anclado en la esquina inferior izquierda de la figura
    texto = fig.text(0.02, 0.54, "", va="top", ha="left", fontsize=8.5,
                     bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))

    def redibujar():
        for extra in [a for a in fig.axes if a not in (ax, ax_radio, ax_slider)]:
            extra.remove()                    # quita el eje doble anterior
        ax.clear()
        texto.set_text(VISTAS[estado["vista"]](ax, estado["res"]))
        fig.canvas.draw_idle()

    def al_elegir_vista(etiqueta):
        estado["vista"] = etiqueta
        redibujar()

    def al_mover_slider(valor):
        estado["res"] = calcular_resultados(int(valor))
        redibujar()

    radio.on_clicked(al_elegir_vista)
    slider.on_changed(al_mover_slider)
    redibujar()
    return {"fig": fig, "ax": ax, "radio": radio, "slider": slider,
            "texto": texto, "estado": estado}


def mostrar_dashboard(calcular_resultados, n_inicial=1000):
    # Crea el dashboard y abre la ventana.
    crear_dashboard(calcular_resultados, n_inicial)
    plt.show()
