import numpy as np


# ============================================================
# 0. OPERACIONES BÁSICAS
# ============================================================

def my_dot(U: np.ndarray, V: np.ndarray) -> float:
    """Producto escalar de dos vectores 1D."""
    U = np.asarray(U, dtype=float)
    V = np.asarray(V, dtype=float)
    if U.ndim != 1 or V.ndim != 1 or U.shape != V.shape:
        raise ValueError("U y V deben ser vectores 1D de la misma longitud.")
    return float(np.sum(U * V))


def my_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Producto matricial usando operaciones vectorizadas de NumPy."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError("Dimensiones incompatibles para multiplicar A y B.")
    return np.sum(A[:, :, None] * B[None, :, :], axis=1)


def my_transpose(A: np.ndarray) -> np.ndarray:
    """Transpuesta de una matriz."""
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A debe ser una matriz bidimensional.")
    return A.T


# ============================================================
# 1. SISTEMAS LINEALES
# ============================================================

def my_gauss(A_in: np.ndarray, b_in: np.ndarray) -> np.ndarray:
    """
    Eliminación de Gauss con pivoteo parcial.
    Se vectoriza la eliminación de todas las filas inferiores en cada paso.
    """
    A = np.array(A_in, dtype=float, copy=True)
    b = np.array(b_in, dtype=float, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A debe ser una matriz cuadrada.")
    n = A.shape[0]
    if b.shape != (n,):
        raise ValueError("b debe ser un vector con una entrada por fila de A.")

    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(A[k:, k])))
        if np.isclose(A[pivot_row, k], 0.0):
            raise np.linalg.LinAlgError("La matriz es singular o casi singular.")

        if pivot_row != k:
            A[[k, pivot_row], :] = A[[pivot_row, k], :]
            b[[k, pivot_row]] = b[[pivot_row, k]]

        factors = A[k + 1:, k] / A[k, k]
        A[k + 1:, k:] -= factors[:, None] * A[k, k:]
        b[k + 1:] -= factors * b[k]

    if np.isclose(A[-1, -1], 0.0):
        raise np.linalg.LinAlgError("La matriz es singular o casi singular.")

    # Sustitución hacia atrás. La suma de cada fila se calcula vectorizadamente.
    x = np.zeros(n, dtype=float)
    for k in range(n - 1, -1, -1):
        x[k] = (b[k] - np.sum(A[k, k + 1:] * x[k + 1:])) / A[k, k]
    return x


def solver_lu(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solución mediante LU de SciPy (método de referencia, no propio)."""
    from scipy.linalg import lu_factor, lu_solve
    LU, piv = lu_factor(np.asarray(A, dtype=float))
    return lu_solve((LU, piv), np.asarray(b, dtype=float))


def my_jacobi(A: np.ndarray, b: np.ndarray,
              tolerance: float = 1e-10,
              max_iter: int = 10000) -> np.ndarray:
    """Método iterativo de Jacobi."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError("Dimensiones incompatibles.")
    D = np.diag(A)
    if np.any(np.isclose(D, 0.0)):
        raise ValueError("Jacobi no puede utilizarse si hay ceros en la diagonal.")
    R = A - np.diagflat(D)
    x = np.zeros_like(b)

    for _ in range(max_iter):
        x_new = (b - R @ x) / D
        if np.linalg.norm(x_new - x) <= tolerance:
            return x_new
        x = x_new
    raise RuntimeError("Jacobi no ha convergido en el máximo de iteraciones.")


def my_gauss_seidel(A: np.ndarray, b: np.ndarray,
                    tolerance: float = 1e-10,
                    max_iter: int = 10000) -> np.ndarray:
    """Método iterativo de Gauss-Seidel."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError("Dimensiones incompatibles.")
    if np.any(np.isclose(np.diag(A), 0.0)):
        raise ValueError("Gauss-Seidel no admite ceros en la diagonal.")

    x = np.zeros_like(b)
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(len(b)):
            left = A[i, :i] @ x[:i]
            right = A[i, i + 1:] @ x_old[i + 1:]
            x[i] = (b[i] - left - right) / A[i, i]
        if np.linalg.norm(x - x_old) <= tolerance:
            return x
    raise RuntimeError("Gauss-Seidel no ha convergido en el máximo de iteraciones.")


# ============================================================
# 2. REGRESIÓN LINEAL / MÍNIMOS CUADRADOS
# ============================================================

def my_vandermonde_reg(x: np.ndarray, N: int, M: int = None) -> np.ndarray:
    """Matriz de Vandermonde con potencias crecientes: 1, x, x², ..."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x debe ser un vector.")
    if M is None:
        M = len(x)
    if M != len(x) or N < 1:
        raise ValueError("M debe coincidir con len(x) y N debe ser positivo.")
    return x[:, None] ** np.arange(N)[None, :]


def my_regression(x: np.ndarray, y: np.ndarray, degree: int = 1) -> np.ndarray:
    """
    Regresión por mínimos cuadrados.
    Devuelve [c0, c1, ..., c_degree], es decir, potencias crecientes.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x e y deben ser vectores de la misma longitud.")
    if degree < 0 or len(x) < degree + 1:
        raise ValueError("No hay suficientes datos para ese grado.")

    V = my_vandermonde_reg(x, degree + 1)
    coeffs, _, rank, _ = np.linalg.lstsq(V, y, rcond=None)
    if rank < degree + 1:
        raise np.linalg.LinAlgError("El ajuste no tiene rango completo.")
    return coeffs


def numpy_regression(x: np.ndarray, y: np.ndarray, degree: int = 1) -> np.ndarray:
    """Referencia np.polyfit, reordenada a potencias crecientes."""
    return np.polyfit(x, y, degree)[::-1]


# ============================================================
# 3. INTERPOLACIÓN
# ============================================================

def my_interpolation_linear(x: np.ndarray, y: np.ndarray,
                            xp: np.ndarray) -> np.ndarray:
    """
    Interpolación lineal vectorizada.
    Fuera del intervalo usa los valores extremos, igual que np.interp.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xp_arr = np.asarray(xp, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x e y deben ser vectores de la misma longitud.")
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("x debe contener al menos dos valores crecientes.")

    indices = np.searchsorted(x, xp_arr, side="right") - 1
    indices = np.clip(indices, 0, len(x) - 2)

    x0 = x[indices]
    x1 = x[indices + 1]
    y0 = y[indices]
    y1 = y[indices + 1]
    result = y0 + (xp_arr - x0) * (y1 - y0) / (x1 - x0)

    result = np.where(xp_arr <= x[0], y[0], result)
    result = np.where(xp_arr >= x[-1], y[-1], result)
    return result


def Lagrange_polynomials(x: np.ndarray, xp: float) -> np.ndarray:
    """Devuelve los valores de los polinomios base de Lagrange en xp."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(np.unique(x)) != len(x):
        raise ValueError("x debe ser un vector con nodos distintos.")
    delta = x[:, None] - x[None, :]
    np.fill_diagonal(delta, 1.0)
    weights = 1.0 / np.prod(delta, axis=1)
    if np.any(np.isclose(xp, x)):
        result = np.zeros(len(x))
        result[np.argmin(np.abs(xp - x))] = 1.0
        return result
    terms = weights / (xp - x)
    return terms / np.sum(terms)


def my_interpolation_lagrange(x: np.ndarray, y: np.ndarray, xp_val: float) -> float:
    """Interpolación polinómica de Lagrange evaluada en un punto."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(np.unique(x)) != len(x):
        raise ValueError("x e y deben tener igual longitud y nodos x distintos.")
    # Fórmula baricéntrica, estable y vectorizada.
    delta = x[:, None] - x[None, :]
    np.fill_diagonal(delta, 1.0)
    weights = 1.0 / np.prod(delta, axis=1)
    exact = np.isclose(xp_val, x)
    if np.any(exact):
        return float(y[np.argmax(exact)])
    terms = weights / (xp_val - x)
    return float(np.sum(terms * y) / np.sum(terms))


def my_interpolation_vandermonde(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coeficientes del polinomio interpolador, en potencias crecientes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(np.unique(x)) != len(x):
        raise ValueError("x e y deben tener igual longitud y nodos x distintos.")
    V = x[:, None] ** np.arange(len(x))[None, :]
    return np.linalg.solve(V, y)


# ============================================================
# 4. INTEGRACIÓN
# ============================================================

def my_trapecio(y: np.ndarray, dx: float) -> float:
    """Regla compuesta del trapecio para muestras equiespaciadas."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 2 or dx <= 0:
        raise ValueError("y debe tener al menos dos datos y dx debe ser positivo.")
    return float(dx * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1]))


def my_trapezoid_xy(y: np.ndarray, x: np.ndarray) -> float:
    """Regla compuesta del trapecio para coordenadas x no necesariamente uniformes."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        raise ValueError("x e y deben ser vectores de igual longitud (mínimo 2).")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x debe ser estrictamente creciente.")
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


def my_simpson(y: np.ndarray, dx: float) -> float:
    """Regla compuesta de Simpson 1/3; exige un número par de intervalos."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3 or dx <= 0:
        raise ValueError("Se necesitan al menos 3 muestras y dx positivo.")
    intervals = len(y) - 1
    if intervals % 2 != 0:
        raise ValueError("Simpson 1/3 requiere un número par de intervalos.")
    return float(dx / 3 * (
        y[0] + y[-1]
        + 4 * np.sum(y[1:-1:2])
        + 2 * np.sum(y[2:-1:2])
    ))


def numpy_integration(y: np.ndarray, x: np.ndarray) -> float:
    """Referencia de integración de NumPy."""
    return float(np.trapezoid(y, x))


# ============================================================
# 5. DERIVACIÓN
# ============================================================

def my_3ptos_centrados(y: np.ndarray, dx: float) -> np.ndarray:
    """
    Diferencias finitas de segundo orden para datos equiespaciados.
    Usa fórmula centrada en el interior y fórmulas de 3 puntos en extremos.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")
    dydx = np.empty_like(y)
    dydx[1:-1] = (y[2:] - y[:-2]) / (2.0 * dx)
    dydx[0] = (-3*y[0] + 4*y[1] - y[2]) / (2.0 * dx)
    dydx[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2.0 * dx)
    return dydx


def my_3ptos_adelantados(y: np.ndarray, dx: float) -> np.ndarray:
    """Aproximación de segundo orden hacia delante (y hacia atrás al final)."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")
    result = np.empty_like(y)
    result[:-2] = (-3*y[:-2] + 4*y[1:-1] - y[2:]) / (2*dx)
    result[-2] = (y[-1] - y[-3]) / (2*dx)
    result[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2*dx)
    return result


def my_3ptos_retrasados(y: np.ndarray, dx: float) -> np.ndarray:
    """Aproximación de segundo orden hacia atrás (y hacia delante al inicio)."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")
    result = np.empty_like(y)
    result[0] = (-3*y[0] + 4*y[1] - y[2]) / (2*dx)
    result[1:] = (3*y[1:] - 4*y[:-1] + np.r_[y[0], y[:-2]]) / (2*dx)
    return result


def numpy_derivation(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Referencia de derivación de NumPy."""
    return np.gradient(y, x, edge_order=2)


# ============================================================
# 6. BÚSQUEDA DEL MACH CRÍTICO (cruce de una curva muestreada)
# ============================================================

def my_find_crossing(x: np.ndarray, y: np.ndarray, target: float) -> float:
    """
    Estima por interpolación lineal el primer x donde y alcanza target.
    Devuelve np.nan si no existe cruce.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        raise ValueError("x e y deben ser vectores de igual longitud (mínimo 2).")

    difference = y - target
    crossing_indices = np.where(
        (difference[:-1] == 0) |
        (difference[:-1] * difference[1:] < 0) |
        (difference[1:] == 0)
    )[0]
    if len(crossing_indices) == 0:
        return float("nan")

    i = int(crossing_indices[0])
    if np.isclose(difference[i], 0.0):
        return float(x[i])
    if np.isclose(difference[i + 1], 0.0):
        return float(x[i + 1])
    return float(x[i] + (target - y[i]) * (x[i + 1] - x[i]) /
                 (y[i + 1] - y[i]))


# ============================================================
# FUNCIONES DE REFERENCIA / COMPARACIÓN
# ============================================================

def numpy_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(A, b)


def numpy_interpolation(x: np.ndarray, y: np.ndarray, xp: np.ndarray) -> np.ndarray:
    """Referencia lineal de NumPy (equivalente a my_interpolation_linear)."""
    return np.interp(xp, x, y)
