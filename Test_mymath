import numpy as np
from numpy import allclose, array, cos, linspace, sin
import mymath


def _cuadratica_desplazada(x: float) -> float:
    return x**2 - 2.0 * x - 3.0


def comprobar_sistemas_lineales() -> bool:
    """Compara my_gauss con np.linalg.solve usando los mismos sistemas."""
    a1 = array([[4.0, -1.0], [2.0, 3.0]])
    b1 = array([7.0, 12.0])
    ok1 = bool(allclose(mymath.my_gauss(a1, b1), np.linalg.solve(a1, b1), rtol=1e-9, atol=1e-9))

    a2 = array([[1.0, 2.0, 1.0], [2.0, -1.0, 1.0], [1.0, 1.0, 2.0]])
    b2 = array([7.0, 3.0, 9.0])
    ok2 = bool(allclose(mymath.my_gauss(a2, b2), np.linalg.solve(a2, b2), rtol=1e-9, atol=1e-9))

    return ok1 and ok2


def comprobar_ajuste_lineal() -> bool:
    """Compara ajuste lineal propio con np.polyfit (grado 1) sobre los mismos datos."""
    x_vals = linspace(0.0, 5.0, 6)
    y_vals = -1.5 * x_vals + 4.0

    m_propia, n_propia = mymath.my_regression(x_vals, y_vals)
    m_np, n_np = mymath.numpy_regression(x_vals, y_vals)[::-1]

    return bool(allclose([m_propia, n_propia], [m_np, n_np]))


def comprobar_interpolacion() -> bool:
    """Compara interpolación propia con np.interp usando los mismos puntos."""
    x_grid = linspace(0.0, 10.0, 21)
    y_grid = sin(x_grid)
    x_eval = linspace(0.5, 9.5, 19)

    y_propia = mymath.my_interpolation_lagrange(x_grid, y_grid, x_eval)
    y_np = np.interp(x_eval, x_grid, y_grid)

    return bool(allclose(y_propia, y_np, rtol=1e-6, atol=1e-6))


def comprobar_derivacion() -> bool:
    """Compara derivada numérica propia con np.gradient sobre los mismos arrays."""
    t = linspace(0.0, 2.0, 201)
    y = sin(t)
    dt = t[1] - t[0]
    dy_propia = mymath.my_3ptos_centrados(y, dt)
    dy_np = np.gradient(y, dt)
    return bool(allclose(dy_propia, dy_np, rtol=1e-2, atol=1e-2))


def comprobar_integracion() -> bool:
    """Compara integración propia con np.trapezoid sobre los mismos datos."""
    x = linspace(0.0, 2.0, 201)
    y = 4.0 * (x**3)
    dx = x[1] - x[0]

    val_propia = mymath.my_trapecio(y, dx)
    val_np = np.trapezoid(y, x)  # o np.trapezoid(y, dx=dx)

    return bool(allclose(val_propia, val_np, rtol=1e-8, atol=1e-8))


def comprobar_raices() -> bool:
    """Compara my_newton con np.roots sobre el mismo polinomio x^2 - 2x - 3."""
    # Coeficientes de x^2 - 2x - 3 = 0 -> raíces esperadas: 3.0 y -1.0
    raices_np = np.sort(np.roots([1.0, -2.0, -3.0]))

    r1 = mymath.my_Newton(_cuadratica_desplazada, x0=-2.0)
    r2 = mymath.my_Newton(_cuadratica_desplazada, x0=5.0)
    raices_propias = np.sort(array([r1, r2]))

    return bool(allclose(raices_propias, raices_np, rtol=1e-8, atol=1e-8))


def ejecutar_comparaciones() -> None:
    """Ejecuta todas las comparaciones propia vs NumPy."""
    pruebas = [
        comprobar_sistemas_lineales,
        comprobar_ajuste_lineal,
        comprobar_interpolacion,
        comprobar_derivacion,
        comprobar_integracion,
        comprobar_raices,
    ]

    ok_count = 0
    for prueba in pruebas:
        coincide = prueba()
        estado = "PASS" if coincide else "FAIL"
        print(f"[{estado}] {prueba.__name__}")
        if coincide:
            ok_count += 1

    print(f"\nCoincidencias: {ok_count}/{len(pruebas)}")


if __name__ == "__main__":
    ejecutar_comparaciones()
