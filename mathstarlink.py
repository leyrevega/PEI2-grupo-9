import numpy as np


def sustitucion_atras(U, y):
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def sustitucion_adelante(L, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def es_diagonalmente_dominante(A):
    diagonal = np.abs(np.diag(A))
    resto = np.abs(A).sum(axis=1) - diagonal
    return bool(np.all(diagonal > resto))


def gauss_numpy(A, b):
    return np.linalg.solve(A, b)


def gauss_propio(A, b, tol=1e-12):
    n = len(b)
    Ab = np.column_stack((A, b)).astype(float)

    for k in range(n - 1):
        p = k + np.argmax(np.abs(Ab[k:, k]))
        if abs(Ab[p, k]) < tol:
            raise ValueError("Matriz singular: no hay solución única.")
        if p != k:
            Ab[[k, p]] = Ab[[p, k]]
        factores = Ab[k + 1:, k] / Ab[k, k]
        Ab[k + 1:, k:] -= np.outer(factores, Ab[k, k:])

    if abs(Ab[-1, -2]) < tol:
        raise ValueError("Matriz singular: no hay solución única.")
    return sustitucion_atras(Ab[:, :n], Ab[:, n])


def lu_descomposicion(A, tol=1e-12):
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n - 1):
        p = k + np.argmax(np.abs(U[k:, k]))
        if abs(U[p, k]) < tol:
            raise ValueError("Matriz singular: no hay factorización LU.")
        if p != k:
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            P[[k, p]] = P[[p, k]]

        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])

    if abs(U[-1, -1]) < tol:
        raise ValueError("Matriz singular: no hay factorización LU.")
    return P, L, np.triu(U)


def resolver_lu(A, b, factorizacion=None):
    P, L, U = factorizacion if factorizacion is not None else lu_descomposicion(A)
    y = sustitucion_adelante(L, P @ b)
    return sustitucion_atras(U, y)


def jacobi(A, b, x0=None, tol=1e-10, max_iter=500):
    D = np.diag(A)
    R = A - np.diagflat(D)
    x = np.zeros(len(b)) if x0 is None else np.asarray(x0, dtype=float).copy()
    errores = []

    for _ in range(max_iter):
        x_nuevo = (b - R @ x) / D
        error = np.linalg.norm(x_nuevo - x, np.inf)
        errores.append(error)
        x = x_nuevo
        if error < tol:
            break
    else:
        raise RuntimeError("Jacobi no convergió.")
    return x, np.array(errores)


def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=500):
    n = len(b)
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
    errores = []

    for _ in range(max_iter):
        x_viejo = x.copy()
        for i in range(n):
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
        error = np.linalg.norm(x - x_viejo, np.inf)
        errores.append(error)
        if error < tol:
            break
    else:
        raise RuntimeError("Gauss-Seidel no convergió.")
    return x, np.array(errores)


def ajustar_recta(x, y):
    X = np.column_stack((x, np.ones_like(x)))
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    return theta[0], theta[1]


def my_regression(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("x e y deben tener el mismo tamaño y al menos 2 puntos")
    x_medio = np.mean(x)
    y_medio = np.mean(y)
    m = np.sum((x - x_medio) * (y - y_medio)) / np.sum((x - x_medio) ** 2)
    c = y_medio - m * x_medio
    return m, c


def interpolar_densidad_log(h, h_tab, rho_tab):
    ln_rho = np.interp(h, h_tab, np.log(rho_tab))
    return np.exp(ln_rho)


def buscar_cruce(tiempo, altitud, altitud_critica):
    diferencia = altitud - altitud_critica
    indices = np.flatnonzero(diferencia[:-1] * diferencia[1:] <= 0)
    if indices.size == 0:
        return None
    i = indices[0]
    fraccion = (altitud_critica - altitud[i]) / (altitud[i + 1] - altitud[i])
    return tiempo[i] + fraccion * (tiempo[i + 1] - tiempo[i])


def myintegral_trapecio(t, y):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.sum((y[:-1] + y[1:]) * np.diff(t) / 2)


def _mysimpson_13(y, inicio, fin, paso):
    impares = sum(y[inicio + 1:fin:2])
    pares = sum(y[inicio + 2:fin:2])
    return paso / 3 * (y[inicio] + y[fin] + 4 * impares + 2 * pares)


def myintegral_simpson(t, y):
    n = len(t) - 1
    if n < 2:
        raise ValueError("Simpson necesita al menos 3 puntos")
    paso = t[1] - t[0]
    if n % 2 == 0:
        return _mysimpson_13(y, 0, n, paso)
    m = n - 3
    parte_13 = _mysimpson_13(y, 0, m, paso) if m > 0 else 0.0
    parte_38 = 3 * paso / 8 * (y[m] + 3 * y[m + 1] + 3 * y[m + 2] + y[m + 3])
    return parte_13 + parte_38


def _mypendientes(t, y):
    return [(y2 - y1) / (t2 - t1) for t1, t2, y1, y2 in zip(t, t[1:], y, y[1:])]


def myderivada_adelantada(t, y):
    pendientes = _mypendientes(t, y)
    return pendientes + [pendientes[-1]]


def myderivada_retardada(t, y):
    pendientes = _mypendientes(t, y)
    return [pendientes[0]] + pendientes


def myderivada_centrada(t, y):
    paso = t[1] - t[0]
    borde_izquierdo = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * paso)
    borde_derecho = (3 * y[-1] - 4 * y[-2] + y[-3]) / (2 * paso)
    interior = [(y[i + 1] - y[i - 1]) / (t[i + 1] - t[i - 1])
                for i in range(1, len(t) - 1)]
    return [borde_izquierdo] + interior + [borde_derecho]

