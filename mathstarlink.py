"""
matematicas.py
==============
FICHERO 2/5: métodos numéricos para resolver el sistema lineal A·x = b.

Métodos incluidos
-----------------
Directos (dan la solución "exacta" salvo redondeo):
    1. gauss_numpy     -> Gauss/LU ya hecho por la librería (np.linalg.solve)
    2. gauss_propio    -> eliminación de Gauss con pivoteo parcial
    3. lu_descomposicion + resolver_lu -> factorización P·A = L·U

Iterativos (van aproximando la solución hasta alcanzar una tolerancia):
    4. jacobi          -> método de Jacobi, totalmente vectorizado
    5. gauss_seidel    -> método de Gauss-Seidel

Sobre los bucles y la rúbrica ("sin bucles for innecesarios en arrays"):
las operaciones sobre filas y columnas se hacen con slicing y productos
de NumPy (vectorizadas). Los únicos bucles que quedan son los que son
IMPOSIBLES de vectorizar porque cada paso depende del anterior:
    - el bucle sobre las n columnas pivote en Gauss y LU,
    - las sustituciones (cada incógnita necesita las ya calculadas),
    - las iteraciones de los métodos iterativos.
Son bucles sobre n=3 incógnitas o sobre iteraciones, no sobre los 1000
datos de telemetría.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def sustitucion_atras(U, y):
    """Resuelve U·x = y con U TRIANGULAR SUPERIOR (de la última fila a la primera).

    La última ecuación solo tiene una incógnita, se despeja; la anterior
    tiene dos, pero una ya la conocemos; y así hacia arriba.
    """
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        # U[i, i+1:] @ x[i+1:] = suma de lo ya conocido (producto escalar)
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def sustitucion_adelante(L, b):
    """Resuelve L·y = b con L TRIANGULAR INFERIOR (de la primera fila a la última)."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def es_diagonalmente_dominante(A):
    """True si |a_ii| > suma de |a_ij| (j != i) en TODAS las filas.

    Es una condición SUFICIENTE para que Jacobi y Gauss-Seidel converjan.
    """
    diagonal = np.abs(np.diag(A))
    resto = np.abs(A).sum(axis=1) - diagonal
    return bool(np.all(diagonal > resto))


# ---------------------------------------------------------------------------
# 1) Gauss "ya hecho" (de la librería)
# ---------------------------------------------------------------------------
def gauss_numpy(A, b):
    """Resuelve A·x = b con NumPy.

    Por dentro np.linalg.solve llama a LAPACK (rutina gesv), que hace una
    factorización LU con pivoteo parcial en código compilado.
    """
    return np.linalg.solve(A, b)


# ---------------------------------------------------------------------------
# 2) Gauss propio (eliminación + sustitución hacia atrás)
# ---------------------------------------------------------------------------
def gauss_propio(A, b, tol=1e-12):
    """Eliminación de Gauss con pivoteo parcial.

    Idea: convertir A en una matriz triangular superior restando múltiplos
    de unas filas a otras (sin cambiar la solución) y luego despejar de
    abajo hacia arriba.

    Pasos para cada columna k:
      1. Pivoteo parcial: se elige como pivote el mayor |a_ik| (i >= k) y se
         intercambian filas. Evita dividir entre números pequeños o cero.
      2. Se calculan los factores m_i = a_ik / a_kk de todas las filas de
         abajo A LA VEZ (vectorizado).
      3. Se resta m_i * (fila k) a cada fila de abajo con un producto
         exterior (np.outer), sin bucle sobre filas.
    """
    n = len(b)
    Ab = np.column_stack((A, b)).astype(float)   # matriz ampliada [A | b]

    for k in range(n - 1):
        # 1) Pivoteo parcial
        p = k + np.argmax(np.abs(Ab[k:, k]))
        if abs(Ab[p, k]) < tol:
            raise ValueError("Matriz singular: no hay solución única.")
        if p != k:
            Ab[[k, p]] = Ab[[p, k]]              # intercambia filas k y p

        # 2) y 3) Eliminación vectorizada de todas las filas inferiores
        factores = Ab[k + 1:, k] / Ab[k, k]
        Ab[k + 1:, k:] -= np.outer(factores, Ab[k, k:])

    if abs(Ab[-1, -2]) < tol:
        raise ValueError("Matriz singular: no hay solución única.")

    # Sistema ya triangular superior: sustitución hacia atrás
    return sustitucion_atras(Ab[:, :n], Ab[:, n])


# ---------------------------------------------------------------------------
# 3) Factorización LU propia
# ---------------------------------------------------------------------------
def lu_descomposicion(A, tol=1e-12):
    """Factoriza P·A = L·U con pivoteo parcial.

    Devuelve:
        P : matriz de permutación (registra los intercambios de filas)
        L : triangular inferior con unos en la diagonal (guarda los factores
            de la eliminación de Gauss)
        U : triangular superior (el resultado de la eliminación)

    Es la misma eliminación de Gauss, pero GUARDANDO los factores en L.
    Esa es la ventaja: la parte cara (factorizar) se hace una sola vez.
    """
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n - 1):
        p = k + np.argmax(np.abs(U[k:, k]))
        if abs(U[p, k]) < tol:
            raise ValueError("Matriz singular: no hay factorización LU.")
        if p != k:
            U[[k, p]] = U[[p, k]]                 # intercambia filas de U
            L[[k, p], :k] = L[[p, k], :k]         # y los factores ya guardados
            P[[k, p]] = P[[p, k]]                 # y lo anota en P

        L[k + 1:, k] = U[k + 1:, k] / U[k, k]     # factores de la columna k
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])

    if abs(U[-1, -1]) < tol:
        raise ValueError("Matriz singular: no hay factorización LU.")

    return P, L, np.triu(U)   # triu limpia los restos ~1e-17 bajo la diagonal


def resolver_lu(A, b, factorizacion=None):
    """Resuelve A·x = b usando LU.

    P·A = L·U  ->  A·x = b  se convierte en  L·(U·x) = P·b, que son dos
    sistemas triangulares (baratos):
        1) L·y = P·b   (sustitución hacia adelante)
        2) U·x = y     (sustitución hacia atrás)

    Si ya se tiene la factorización (P, L, U) se puede pasar para no
    repetirla cuando cambia solo el vector b.
    """
    P, L, U = factorizacion if factorizacion is not None else lu_descomposicion(A)
    y = sustitucion_adelante(L, P @ b)
    return sustitucion_atras(U, y)


# ---------------------------------------------------------------------------
# 4) Jacobi (propio, totalmente vectorizado)
# ---------------------------------------------------------------------------
def jacobi(A, b, x0=None, tol=1e-10, max_iter=500):
    """Método iterativo de Jacobi.

    Se separa A = D + R (D = diagonal, R = el resto). De A·x = b:
        D·x = b - R·x   ->   x_nuevo = (b - R·x_viejo) / D

    Todas las incógnitas se actualizan A LA VEZ con valores de la iteración
    anterior, por eso se escribe en una sola línea vectorizada.

    Devuelve (x, errores): la solución y el error de cada iteración
    (norma infinito de x_nuevo - x_viejo), útil para dibujar la convergencia.
    """
    D = np.diag(A)                       # vector con la diagonal
    R = A - np.diagflat(D)               # A sin diagonal
    x = np.zeros(len(b)) if x0 is None else np.asarray(x0, dtype=float).copy()
    errores = []

    for _ in range(max_iter):            # iteraciones: inevitables
        x_nuevo = (b - R @ x) / D
        error = np.linalg.norm(x_nuevo - x, np.inf)
        errores.append(error)
        x = x_nuevo
        if error < tol:
            break
    else:
        raise RuntimeError("Jacobi no convergió en max_iter iteraciones.")

    return x, np.array(errores)


# ---------------------------------------------------------------------------
# 5) Gauss-Seidel (propio)
# ---------------------------------------------------------------------------
def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=500):
    """Método iterativo de Gauss-Seidel.

    Como Jacobi, pero cada incógnita usa YA los valores nuevos de las
    anteriores dentro de la misma iteración:
        x_i = ( b_i - sum_{j<i} a_ij·x_j(NUEVO) - sum_{j>i} a_ij·x_j(VIEJO) ) / a_ii

    Por eso suele converger en menos iteraciones que Jacobi. Esa dependencia
    (x_i necesita el x_{i-1} recién calculado) hace que NO se pueda vectorizar
    la actualización de las incógnitas; sí se vectorizan las sumas con
    productos escalares.
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
    errores = []

    for _ in range(max_iter):            # iteraciones
        x_viejo = x.copy()
        for i in range(n):               # una incógnita tras otra (secuencial)
            # x[:i] ya es NUEVO; x[i+1:] todavía es VIEJO
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
        error = np.linalg.norm(x - x_viejo, np.inf)
        errores.append(error)
        if error < tol:
            break
    else:
        raise RuntimeError("Gauss-Seidel no convergió en max_iter iteraciones.")

    return x, np.array(errores)










#APARTADO 2 Y 3


"""Herramientas matemáticas genéricas (no saben nada de física)."""
import numpy as np


def ajustar_recta(x, y):
    """Ajuste por mínimos cuadrados y = m*x + c con numpy (matriz de diseño).

    Devuelve (m, c).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # Matriz de diseño: columna 1 = x (multiplica a m), columna 2 = unos (multiplica a c)
    X = np.column_stack((x, np.ones_like(x)))
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    return theta[0], theta[1]


def my_regression(x, y):
    """Ajuste por mínimos cuadrados y = m*x + c programado desde cero.

    Usa la solución analítica (derivar el error cuadrático e igualar a 0):
        m = sum((x - x_medio) * (y - y_medio)) / sum((x - x_medio)**2)
        c = y_medio - m * x_medio
    Está totalmente vectorizado (sin bucles for/while).

    Devuelve (m, c).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("x e y deben tener el mismo tamaño y al menos 2 puntos")

    x_medio = np.mean(x)
    y_medio = np.mean(y)

    # Centrar los datos evita restar números grandes casi iguales
    m = np.sum((x - x_medio) * (y - y_medio)) / np.sum((x - x_medio) ** 2)
    c = y_medio - m * x_medio
    return m, c


def interpolar_densidad_log(h, h_tab, rho_tab):
    """Interpola la densidad en escala logarítmica.

    h: altitudes donde evaluar [km]; h_tab, rho_tab: tabla (h_tab creciente).
    Devuelve rho(h) [kg/m^3].
    """
    ln_rho = np.interp(h, h_tab, np.log(rho_tab))  # interpolación lineal de ln(rho)
    return np.exp(ln_rho)                           # volvemos a la escala real






#APARTADO 4

# Importamos NumPy y le ponemos el nombre corto np.
# NumPy nos permite trabajar con muchos datos a la vez usando arrays.
import numpy as np


# Creamos una funcion llamada buscar_cruce.
# Recibe tres cosas:
# - tiempo: todos los instantes de la mision.
# - altitud: la altitud del satelite en cada instante.
# - altitud_critica: la altura que queremos saber cuando se alcanza.
def buscar_cruce(tiempo, altitud, altitud_critica):
    """
    Busca cuando la altitud cruza una altitud critica.
    Usa cambio de signo + interpolacion lineal.
    """

    # Restamos la altitud critica a todas las altitudes.
    # Ejemplo: si la altitud es 370 y el limite es 375, sale -5.
    # Si la altitud es 380, sale +5.
    # Por eso un cambio de negativo a positivo nos indica que hemos cruzado el limite.
    diferencia = altitud - altitud_critica

    # Comparamos cada valor con el siguiente multiplicandolos.
    # diferencia[:-1] = todos los valores menos el ultimo.
    # diferencia[1:]  = todos los valores menos el primero.
    # Asi se forman parejas de vecinos: 0 con 1, 1 con 2, 2 con 3...
    # Si el producto es negativo o cero, hay cambio de signo.
    producto_vecinos = diferencia[:-1] * diferencia[1:]

    # np.where busca donde se cumple producto_vecinos <= 0.
    # Nos devuelve las posiciones donde hay un posible cruce.
    # [0] se usa porque np.where devuelve el resultado dentro de una tupla.
    indices_cruce = np.where(producto_vecinos <= 0)[0]

    # Si no encontramos ningun cruce, la lista de posiciones esta vacia.
    # En ese caso devolvemos None, que significa que no hay resultado.
    if len(indices_cruce) == 0:
        return None

    # Si hay cruce, cogemos el primero.
    # i es la posicion del punto justo anterior al cruce.
    i = indices_cruce[0]

    # Guardamos por separado los dos tiempos que rodean el cruce.
    t1 = tiempo[i]
    t2 = tiempo[i + 1]

    # Guardamos tambien las dos altitudes que rodean el cruce.
    h1 = altitud[i]
    h2 = altitud[i + 1]

    # Ahora afinamos el resultado con una interpolacion lineal.
    # Calculamos que fraccion del camino entre h1 y h2 falta
    # para llegar exactamente a altitud_critica.
    fraccion = (altitud_critica - h1) / (h2 - h1)

    # Aplicamos esa misma fraccion al intervalo de tiempo.
    # Asi obtenemos un instante mas preciso que simplemente elegir
    # el punto de la tabla que este mas cerca.
    t_cruce = t1 + fraccion * (t2 - t1)

    # Devolvemos el instante calculado.
    return t_cruce







#APARTADO 5 Y 6





# """
# mymath.py  (fichero "Math")
# ===========================
# Métodos numéricos de integración y derivación, programados DESDE CERO y en
# estilo DECLARATIVO.

# - Sin bibliotecas: este fichero no tiene ningún import. Solo usa funciones
#   que trae Python de serie (sum, zip, len) y operaciones aritméticas.
# - Declarativo: cada función describe QUÉ se calcula sobre secuencias
#   completas (comprensiones de lista, zip, sum y rebanadas), en vez de
#   explicar CÓMO hacerlo paso a paso con índices, bucles for y variables
#   acumuladoras que se modifican (estilo imperativo).
# - Funciona con listas y con cualquier secuencia que se pueda recortar con
#   rebanadas (y[1:]).

# Las comparaciones con NumPy (que sí usan biblioteca) NO están aquí: están
# en fisica.py.

# Convención: reciben el tiempo t y los datos y (misma longitud). Simpson
# y los bordes de la derivada centrada suponen un paso de tiempo uniforme.

# Truco que se repite: zip(t, t[1:], y, y[1:]) empareja cada punto con su
# vecino de delante, sin usar índices.
# """


# ===========================================================================
# INTEGRACIÓN: calcular el área bajo la curva y(t)
# ===========================================================================

def myintegral_trapecio(t, y):
    # """
    # Regla del trapecio compuesta.

    # Entre cada par de puntos vecinos se sustituye la curva por una recta y
    # el área total es la suma de todos los trapecios:
    #     (y_i + y_{i+1}) / 2 * (t_{i+1} - t_i)
    # Error: proporcional a dt^2 (orden 2).
    # """
    return sum((y1 + y2) / 2 * (t2 - t1)
               for t1, t2, y1, y2 in zip(t, t[1:], y, y[1:]))


def _mysimpson_13(y, inicio, fin, paso):
    # """
    # Simpson 1/3 entre las posiciones inicio y fin (incluidas).
    # Necesita un número PAR de intervalos, es decir, (fin - inicio) par.
    # Pesos: 1, 4, 2, 4, 2, ..., 4, 1, multiplicados por paso/3.
    # Las rebanadas [a:b:2] seleccionan de dos en dos: las posiciones impares
    # (peso 4) y las pares (peso 2) de en medio.
    # """
    con_peso_4 = sum(y[inicio + 1:fin:2])
    con_peso_2 = sum(y[inicio + 2:fin:2])
    return paso / 3 * (y[inicio] + y[fin] + 4 * con_peso_4 + 2 * con_peso_2)


def myintegral_simpson(t, y):
    # """
    # Regla de Simpson compuesta.

    # En vez de rectas, ajusta una parábola por cada 3 puntos consecutivos
    # (2 intervalos). Error: proporcional a dt^4 (orden 4), mucho mejor que el
    # trapecio cuando la curva es suave.

    # Problema: Simpson 1/3 necesita un número PAR de intervalos. Con 1000
    # puntos hay 999 intervalos (impar). Solución habitual: Simpson 1/3 en los
    # primeros n-3 intervalos (queda par) y Simpson 3/8, que usa 3 intervalos,
    # en los 3 últimos.
    # """
    n = len(t) - 1                                # número de intervalos
    if n < 2:
        raise ValueError("Simpson necesita al menos 3 puntos")
    paso = t[1] - t[0]                            # paso uniforme

    if n % 2 == 0:
        return _mysimpson_13(y, 0, n, paso)

    m = n - 3                                     # n impar -> m es par
    parte_13 = _mysimpson_13(y, 0, m, paso) if m > 0 else 0.0
    parte_38 = 3 * paso / 8 * (y[m] + 3 * y[m + 1] + 3 * y[m + 2] + y[m + 3])
    return parte_13 + parte_38


# ===========================================================================
# DERIVACIÓN: calcular dy/dt a partir de los puntos
# Todas devuelven una LISTA con la misma longitud que y.
# ===========================================================================

def _mypendientes(t, y):
    # """Pendiente de cada intervalo: (y_{i+1} - y_i) / (t_{i+1} - t_i)."""
    return [(y2 - y1) / (t2 - t1)
            for t1, t2, y1, y2 in zip(t, t[1:], y, y[1:])]


def myderivada_adelantada(t, y):
    # """
    # Diferencia ADELANTADA (forward): mira el punto de DELANTE.
    #     y'i ≈ (y{i+1} - y_i) / dt
    # Error de orden 1 (proporcional a dt). En realidad estima la pendiente
    # en la mitad del intervalo, no en t_i, y de ahí viene el error.
    # El último punto no tiene vecino delante: ahí se repite la pendiente del
    # último intervalo (la de la retardada).
    # """
    pendientes = _mypendientes(t, y)
    return pendientes + [pendientes[-1]]


def myderivada_retardada(t, y):
    # """
    # Diferencia RETARDADA (backward): mira el punto de DETRÁS.
    #     y'i ≈ (y_i - y{i-1}) / dt
    # Error de orden 1 (proporcional a dt). En realidad estima la pendiente

    pendientes = _mypendientes(t, y)
    return [pendientes[0]] + pendientes


def myderivada_centrada(t, y):
    # """
    # Diferencia CENTRADA: mira el punto de detrás y el de delante.
    #     y'i ≈ (y{i+1} - y_{i-1}) / (t_{i+1} - t_{i-1})
    # Error de orden 2 (proporcional a dt^2): la mejor de las tres porque los
    # errores de los dos lados se compensan.
    # En los dos extremos no hay vecino a un lado, así que se usan fórmulas
    # unilaterales de segundo orden (misma precisión que la centrada).
    # """
    paso = t[1] - t[0]
    borde_izquierdo = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * paso)
    borde_derecho = (3 * y[-1] - 4 * y[-2] + y[-3]) / (2 * paso)
    interior = [(y3 - y1) / (t3 - t1)
                for t1, t3, y1, y3 in zip(t, t[2:], y, y[2:])]
    return [borde_izquierdo] + interior + [borde_derecho]
