import numpy as np

# NOTA: el archivo "mymath (1).py" debe guardarse como "mymath.py"
# en la misma carpeta que este script.
from mymath import (
    my_gauss,
    solver_lu,
    my_regression,
    my_3ptos_centrados,
    my_trapecio,
)

# np.trapezoid existe en NumPy >= 2.0; en versiones anteriores se llama np.trapz
_trapz_numpy = getattr(np, "trapezoid", None) or getattr(np, "trapz")


# ============================================================
# FUNCIONES AUXILIARES (ya no están en mymath, se definen aquí)
# ============================================================

def my_interpolation_linear(x, y, xq):
    """
    Interpolación lineal a trozos (x creciente).
    Acepta escalar o vector xq. Fuera del rango tabulado mantiene
    el valor del extremo (mismo comportamiento que np.interp).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xq = np.asarray(xq, dtype=float)

    idx = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    x0, x1 = x[idx], x[idx + 1]
    y0, y1 = y[idx], y[idx + 1]
    s = np.clip((xq - x0) / (x1 - x0), 0.0, 1.0)
    return y0 + s * (y1 - y0)


def my_find_crossing(x, y, valor):
    """
    Primer instante en que y cruza 'valor', estimado por interpolación
    lineal entre las dos muestras que rodean el cruce.
    Devuelve np.nan si no hay cruce.
    """
    x = np.asarray(x, dtype=float)
    d = np.asarray(y, dtype=float) - valor

    candidatos = np.flatnonzero(d[:-1] * d[1:] <= 0)
    if len(candidatos) == 0:
        return np.nan

    i = candidatos[0]
    if d[i] == 0:
        return x[i]
    return x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])


# ============================================================
# DATOS OFICIALES DEL PROYECTO
# ============================================================

# 1. Calibración del sensor: voltaje [V] y fuerza [kN]
voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

# 2. Geometría estática y cargas
matriz_estatica = np.array([
    [1.0,  1.0,  1.0],
    [0.0,  1.5, -1.5],
    [-2.0, 1.0,  1.0]
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])

# 3. Atmósfera estándar: altitud [m], temperatura [K], presión [Pa]
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([
    288.15, 275.15, 262.15, 249.15,
    236.15, 223.15, 216.65, 216.65
])
P_atm = np.array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

# 4. Telemetría: tiempo [s] y velocidad [m/s]
t_vuelo = np.linspace(0.0, 60.0, 1200)  # 20 Hz
v_vuelo = 800.0 * np.sin(np.pi * t_vuelo / 60.0) * np.exp(-0.02 * t_vuelo)


# ============================================================
# APARTADO 1. BALANCE DE MASAS: A x = b
# ============================================================

def apartado_1():
    """Calcula las reacciones en los tres apoyos mediante Gauss."""
    reacciones = my_gauss(matriz_estatica, vector_cargas)

    # Referencias independientes: LU (scipy) y NumPy
    reacciones_lu = solver_lu(matriz_estatica, vector_cargas)
    reacciones_numpy = np.linalg.solve(matriz_estatica, vector_cargas)
    coincide = (np.allclose(reacciones, reacciones_numpy)
                and np.allclose(reacciones_lu, reacciones_numpy))

    print("\n[Apartado 1] Balance de masas")
    print(f"Reacción R1: {reacciones[0]:.4f} N")
    print(f"Reacción R2: {reacciones[1]:.4f} N")
    print(f"Reacción R3: {reacciones[2]:.4f} N")
    print(f"Comprobación con LU y np.linalg.solve: {coincide}")
    print("Interpretación: las tres reacciones calculadas equilibran las cargas y los momentos aplicados.")

    return reacciones


# ============================================================
# APARTADO 2. CALIBRACIÓN DEL MOTOR: REGRESIÓN LINEAL
# ============================================================

def apartado_2():
    """Ajusta F(V) = m*V + c mediante mínimos cuadrados."""
    # my_regression devuelve [c, m] (potencias crecientes)
    coeficientes = my_regression(voltaje_sensor, fuerza_real, degree=1)
    c, m = coeficientes

    # np.polyfit devuelve [m, c]
    m_numpy, c_numpy = np.polyfit(voltaje_sensor, fuerza_real, 1)
    coincide = np.allclose([c, m], [c_numpy, m_numpy])

    print("\n[Apartado 2] Calibración del motor")
    print(f"Recta de calibración: F(V) = {m:.6f} * V + {c:.6f}")
    print(f"Comprobación con np.polyfit: {coincide}")
    print("Interpretación: la pendiente representa el incremento de empuje estimado por cada voltio.")

    return m, c


# ============================================================
# APARTADO 3. PERFIL ATMOSFÉRICO: INTERPOLACIÓN 1D
# ============================================================

def apartado_3_sin_impresion():
    """Versión auxiliar del apartado 3 para reutilizar los datos sin imprimir."""
    h_t = 300.0 * t_vuelo
    T_t = my_interpolation_linear(h_atm, T_atm, h_t)
    return h_t, T_t


def apartado_3():
    """Estima la temperatura que experimenta el cohete a lo largo del vuelo."""
    h_t, T_t = apartado_3_sin_impresion()

    T_numpy = np.interp(h_t, h_atm, T_atm)
    coincide = np.allclose(T_t, T_numpy)

    print("\n[Apartado 3] Perfil atmosférico")
    print(f"Temperatura media estimada: {np.mean(T_t):.2f} K")
    print(f"Comprobación con np.interp: {coincide}")
    print(
        "Interpretación: la temperatura se obtiene interpolando los datos atmosféricos. "
        "Por encima de 14 000 m, al no haber más datos, se mantiene el último valor tabulado."
    )

    return h_t, T_t


# ============================================================
# APARTADO 4. RÉGIMEN TRANSÓNICO: MACH CRÍTICO
# ============================================================

def apartado_4(mach_critico=1.2):
    """Calcula el número de Mach y estima por interpolación el primer cruce."""
    if mach_critico <= 0:
        raise ValueError("El Mach crítico debe ser positivo.")

    h_t, T_t = apartado_3_sin_impresion()

    gamma = 1.4
    R_gas = 287.0  # J/(kg*K)

    a_t = np.sqrt(gamma * R_gas * T_t)
    mach_t = v_vuelo / a_t

    tc = my_find_crossing(t_vuelo, mach_t, mach_critico)

    print("\n[Apartado 4] Búsqueda del régimen transónico")
    print(f"Mach máximo registrado: {np.max(mach_t):.4f}")
    if np.isnan(tc):
        print(f"No se alcanza Mach = {mach_critico:.2f} durante los 60 segundos.")
    else:
        print(f"Primer instante en que se alcanza Mach = {mach_critico:.2f}: {tc:.4f} s")
    print("Interpretación: el instante se estima interpolando entre las dos muestras que rodean el cruce.")

    return t_vuelo, mach_t, tc


# ============================================================
# APARTADO 5. ACELERÓMETRO VIRTUAL: DERIVACIÓN NUMÉRICA
# ============================================================

def apartado_5():
    """Calcula la aceleración longitudinal mediante diferencias finitas."""
    dt = t_vuelo[1] - t_vuelo[0]
    aceleracion = my_3ptos_centrados(v_vuelo, dt)

    aceleracion_numpy = np.gradient(v_vuelo, t_vuelo, edge_order=2)
    coincide = np.allclose(aceleracion, aceleracion_numpy)

    indice_max = int(np.argmax(aceleracion))
    aceleracion_max = aceleracion[indice_max]

    print("\n[Apartado 5] Acelerómetro virtual")
    print(f"Aceleración máxima: {aceleracion_max:.4f} m/s²")
    print(f"Instante de aceleración máxima: {t_vuelo[indice_max]:.4f} s")
    print(f"Comprobación con np.gradient: {coincide}")
    print("Interpretación: la aceleración se obtiene derivando numéricamente la velocidad medida.")

    return t_vuelo, aceleracion


# ============================================================
# APARTADO 6. ALTITUD DE APOGEO: INTEGRACIÓN NUMÉRICA
# ============================================================

def apartado_6():
    """Integra la velocidad entre 0 y 60 s mediante la regla del trapecio."""
    dt = t_vuelo[1] - t_vuelo[0]

    altura_trapecio = my_trapecio(v_vuelo, dt)

    altura_numpy = _trapz_numpy(v_vuelo, t_vuelo)
    coincide = np.isclose(altura_trapecio, altura_numpy)

    print("\n[Apartado 6] Altitud alcanzada")
    print(f"Altitud integrada (trapecio): {altura_trapecio:.4f} m")
    print(f"Comprobación con trapecio de NumPy: {coincide}")
    print("Interpretación: el área bajo la curva velocidad-tiempo estima el desplazamiento vertical acumulado.")

    return altura_trapecio


# ============================================================
# PRUEBA RÁPIDA DE LOS SEIS APARTADOS
# ============================================================

if __name__ == "__main__":
    apartado_1()
    apartado_2()
    apartado_3()
    apartado_4(mach_critico=1.2)
    apartado_5()
    apartado_6()
