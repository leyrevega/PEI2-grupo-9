# Función de anotaciones
def anotar(ax, resultado, interpretacion):
    ax.text(0.02, 0.97, f"{resultado}\n{interpretacion}",
            transform=ax.transAxes,
            va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round",
                      facecolor="white", alpha=0.9))
