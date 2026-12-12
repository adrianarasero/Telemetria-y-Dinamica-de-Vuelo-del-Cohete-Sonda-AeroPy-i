import builtins
from numpy.linalg import norm
from numpy import *
from scipy.linalg import lu_factor, lu_solve

# ==========================================
# 0. OPERACIONES BÁSICAS
# ==========================================

def my_dot(U:ndarray, V:ndarray) -> float:
    return builtins.sum(U[i] * V[i] for i in range(len(U)))

def my_matmul(A:ndarray, B:ndarray) -> ndarray:
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
            raise ValueError("Dimensiones incompatibles para multiplicar A y B.")
    N, K_a = shape(A)
    K_b, M = shape(B)
    if K_a != K_b:
        raise ValueError
    return array([[my_dot(A[i,:], B[:,j])for j in range (M)] for i in range (N)])

def my_traspose(A:ndarray)-> ndarray:
    N = shape(A)[0] 
    M = shape(A)[1]   
    return array([[A[j, i]for j in range(N)] for i in range(M)])

def my_derivative(f, x):
    h = 1e-3
    return((f(x+h)-f(x-h))/(2 * h))
# ==========================================
# 1. SISTEMAS LINEALES
# ==========================================
def pivoting_row_swapping(A, b, k, N):
    s = zeros(N)
    for i in range(k, N):   
        s[i] = amax(abs(A[i, k:N])) 
    pivot = abs(A[k, k] / s[k]) if s[k] != 0 else 0.0
    l = k
    for j in range(k, N): 
        if abs(A[j, k] / s[j]) > pivot: 
            pivot = abs(A[j, k] / s[j])
            l = j
    if pivot == 0.0:  
        raise ValueError("La matriz es singular")
    if l != k: 
        A[[k, l], k:N] = A[[l, k], k:N]  
        (b[k], b[l]) = (b[l], b[k])

def my_gauss(A_in, b_in):
    """Método de Gauss con pivoteo parcial propio"""
    A = A_in.copy().astype(float)
    b = b_in.copy().astype(float).ravel()
    N = len(b)
    x = zeros(N) 

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A debe ser una matriz cuadrada.")
    n = A.shape[0]

    if b.shape != (n,):
            raise ValueError("b debe ser un vector con una entrada por fila de A.")
    
    for i in range(N): 
        pivoting_row_swapping(A, b, i, N)
        for k in range(i+1, N):  
            c = A[k, i] / A[i, i]  
            A[k, :] = A[k, :] - c * A[i, :] 
            b[k] = b[k] - c * b[i] 
    for i in range(N-1, -1, -1):
        x[i] = (b[i] - my_dot(A[i, i+1:N], x[i+1:N])) / A[i, i]
    return x

def solver_lu(A: ndarray, b: ndarray) -> ndarray:
    """Resolución mediante factorización LU"""
    LU, piv = lu_factor(A)
    return lu_solve((LU, piv), b)


def my_jacobi(A: ndarray, b: ndarray, tolerance: float = 1e-10, max_iter: int = 10000) -> ndarray:
    """Método iterativo de Jacobi"""
    A = asarray(A, dtype=float)
    b = asarray(b, dtype=float).ravel()

    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError("Dimensiones incompatibles.")

    N = len(b)
    x = zeros_like(b)
    D = array([A[i, i] for i in range(N)])
    R = array([[A[i, j] if i != j else 0 for j in range(N)] for i in range(N)])

    if any(abs(D) < 1e-12):
        raise ValueError("Hay ceros en la diagonal; Jacobi no puede dividir entre cero.")

    for _ in range(max_iter):
        Rx = array([my_dot(R[i, :], x) for i in range(N)])  
        x_new = (b - Rx) / D
        if norm(x_new - x) <= tolerance:
            return x_new
        x = x_new
    raise RuntimeError("Jacobi no ha convergido en el máximo de iteraciones.")



def my_gauss_seidel(A: ndarray, b: ndarray) -> ndarray:
    """Método iterativo de Gauss-Seidel"""
    N = len(b)
    x1, x2, b1 = zeros(N), zeros(N), zeros(N)
    Error, tolerance = 1, 1e-10 
    k, max_iter = 0, 100
    while Error > tolerance and k < max_iter: 
        x1[:] = x2[:]  
        for i in range(N):
            b1[i] = b[i] - my_dot(A[i, i+1:], x1[i+1:])  
        for i in range(N):
            x2[i] = (b1[i] - my_dot(A[i, :i], x2[:i])) / A[i, i] 
        Error = norm(x2 - x1)
        k += 1
    return x2


# ==========================================
# 2. REGRESIÓN
# ==========================================
def my_vandermonde_reg(x: ndarray, N: int, M: int) -> ndarray: 
    return array([[x[j]**i for i in range(N)] for j in range(M)]) 

def my_regression(x: ndarray, y: ndarray, degree=1) -> ndarray:
    """Regresión por mínimos cuadrados con Vandermonde propio"""

    x = asarray(x, dtype=float)
    y = asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x e y deben ser vectores de la misma longitud.")
    if degree < 0 or len(x) < degree + 1:
        raise ValueError("No hay suficientes datos para ese grado.")
    
    M = len(x)
    N = degree + 1
    A = my_vandermonde_reg(x, N, M) 
    AtA = matmul(my_traspose(A), A)
    AtY = matmul(my_traspose(A), y)
    w = my_gauss(AtA, AtY).ravel()
    return w  # Coeficientes [c0, c1, ...]

def numpy_regression(x: ndarray, y: ndarray, degree=1) -> ndarray:
    """Regresión utilizando numpy.polyfit."""
    return polyfit(x, y, degree)


# ==========================================
# 3. INTERPOLACIÓN
# ==========================================
def lagrange_basis(x: ndarray, xp_val: ndarray) -> ndarray:
  """Evalúa los polinomios base de Lagrange l_j(xp_val) para los nodos x."""
  x = asarray(x, dtype=float)
  xp_arr = asarray(xp_val, dtype=float)
  es_escalar = xp_arr.ndim == 0
  xp_1d = atleast_1d(xp_arr)

  n_pts = len(x)
  L = ones((n_pts, len(xp_1d)), dtype=float)

  for j in range(n_pts):
    for i in range(n_pts):
      if i != j:
        denom = x[j] - x[i]
        if isclose(denom, 0.0):
          raise ValueError(
              "Los nodos x deben ser distintos entre sí para Lagrange."
          )
        L[j] *= (xp_1d - x[i]) / denom

  return L[:, 0] if es_escalar else L


def my_interpolation_lagrange(x: ndarray, y: ndarray, xp_val: ndarray) -> ndarray:
  """Interpolación por polinomios de Lagrange en un punto o array de puntos."""
  y = asarray(y, dtype=float)
  L = lagrange_basis(x, xp_val)
  if L.ndim == 1:
    return float(my_dot(L, y))
  # Si xp_val es un array de puntos, L tiene forma (N, M) y y tiene forma (N,)
  return L.T @ y

def my_interpolation_vandermonde(x, y):
    """Interpolación exacta por matriz de Vandermonde"""
    N = len(x)
    A = array([[x[i]**j for j in range(N)] for i in range(N)])
    return my_gauss(A, y)

# ==========================================
# 4. ECUACIÓN NO LINEAL
# ==========================================
def my_Newton(f, x0: float) -> float:
    n_iter = 0
    x = x0
    dx = 1
    while abs(dx) > 1e-10 and n_iter < 100:
        derivada = my_derivative(f, x)
        if abs(derivada) < 1e-12:
            raise ValueError("La derivada es nula o demasiado pequeña.")
        dx = -f(x) / derivada
        x = x + dx
        n_iter += 1
    if n_iter == 100 and abs(dx) > 1e-10:
        raise RuntimeError("Newton no ha convergido tras 100 iteraciones.")
    return x

def my_biseccion(f, x1: float, x2: float) -> float:
    n_iter = 0
    if f(x1) * f(x2) > 0:
        raise ValueError("f(x1) y f(x2) deben tener signos opuestos.")
    while abs(x2 - x1) > 1e-8 and n_iter < 100:
        xm = (x2 + x1) / 2
        if f(xm) * f(x2) > 0:
            x2 = xm
        else:
            x1 = xm
        n_iter += 1
    if n_iter==100:
        raise RuntimeError("Bisección no ha convergido tras 100 iteraciones.")
    return (x1+x2)/2
        

# ==========================================
# 5. DERIVACIÓN
# ==========================================
def my_3ptos_centrados(y: ndarray, dx: float) -> ndarray:
    """
    Diferencias finitas de segundo orden para datos equiespaciados.
    Usa fórmula centrada en el interior y fórmulas de 3 puntos en extremos.
    """
    y = asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")
    
    dydx = empty_like(y)
    dydx[1:-1] = (y[2:] - y[:-2]) / (2.0 * dx)
    dydx[0] = (-3*y[0] + 4*y[1] - y[2]) / (2.0 * dx)
    dydx[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2.0 * dx)
    return dydx

def my_3ptos_adelantados(y: ndarray, dx: float) -> ndarray:
    """Aproximación de segundo orden hacia delante (y hacia atrás al final)."""
    y = asarray(y, dtype=float)

    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")
    
    result = empty_like(y)
    result[:-2] = (-3*y[:-2] + 4*y[1:-1] - y[2:]) / (2*dx)
    result[-2] = (y[-1] - y[-3]) / (2*dx)
    result[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2*dx)
    return result


def my_3ptos_retrasados(y: ndarray, dx: float) -> ndarray:
    """Diferencias finitas de segundo orden hacia atrás (y hacia delante al principio)."""
    y = asarray(y, dtype=float)

    if y.ndim != 1 or len(y) < 3 or dx == 0:
        raise ValueError("Se necesitan al menos 3 datos y dx distinto de cero.")

    dydx = empty_like(y)
    dydx[2:] = (3*y[2:] - 4*y[1:-1] + y[:-2]) / (2*dx)
    dydx[1] = (y[2] - y[0]) / (2*dx)
    dydx[0] = (-3*y[0] + 4*y[1] - y[2]) / (2*dx) 
    return dydx


def numpy_derivation(y: ndarray, x: ndarray) -> ndarray:
    """Derivación con numpy.gradient."""
    return gradient(y, x)


# ==========================================
# 6. INTEGRACIÓN
# ==========================================
def my_trapecio(y: ndarray, dx: float) -> float:
    """Regla del trapecio con arrays"""
    return dx / 2 * (y[0] + y[-1] + 2 * sum(y[1:-1]))

def my_simpson(y: ndarray, dx: float) -> float:
    """Regla de Simpson con arrays"""
    N = len(y) - 1
    if N % 2 != 0:
        # Ajuste simple si N no es par
        N = N - 1
    return dx / 3 * (y[0] + y[N] + 4 * sum(y[1:N:2]) + 2 * sum(y[2:N-1:2]))

def numpy_integration(y, x):
    """Integración con numpy (trapz)."""
    return trapezoid(y, x)
