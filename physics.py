from numpy import *
from mymath import * # Mapea nuestro math.py modificado


# Datos de partida del AeroPy
voltaje_sensor = array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real    = array([0.0, 15.2, 31.0, 48.5, 65.3])

matriz_estatica = array([
    [1.0,  1.0,  1.0],  
    [0.0,  1.5, -1.5],  
    [-2.0, 1.0,  1.0]   
])
vector_cargas = array([25000.0, 1500.0, -800.0])  

h_atm = array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])
P_atm = array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

t_vuelo = linspace(0, 60, 1200)  # Muestreo a 20 Hz[cite: 3]
v_vuelo = 800 * sin(pi * t_vuelo / 60) * exp(-0.02 * t_vuelo)

# ========================================
# APARTADO 1
# ========================================

def apartado_1():
    # Comparamos Gauss propio y LU
    reacciones_gauss = my_gauss(matriz_estatica, vector_cargas)
    reacciones_lu = solver_lu(matriz_estatica, vector_cargas)
    print(f"[Apartado 1] Reacciones (Gauss): R1={reacciones_gauss[0]:.2f}N, R2={reacciones_gauss[1]:.2f}N, R3={reacciones_gauss[2]:.2f}N")
    return reacciones_gauss

# ========================================
# APARTADO 2
# ========================================

def apartado_2():
    # Comparamos regresión propia y numpy
    w_propio = my_regression(voltaje_sensor, fuerza_real, degree=1)
    m_np, c_np = numpy_regression(voltaje_sensor, fuerza_real, degree=1)
    # w_propio devuelve [c, m] para orden ascendente
    c, m = w_propio[0], w_propio[1]
    print(f"[Apartado 3] Ordenada en el origen y pendiente = {c:.2f}, {m: .2f}")
    return m, c

# ========================================
# APARTADO 3
# ========================================

def apartado_3():
    h_t = 300 * t_vuelo
    T_t = interp(h_t, h_atm, T_atm)
    print(f"[Apartado 3] Temperatura media estimada: {min(T_t):.2f} K")
    return h_t, T_t

# ========================================
# APARTADO 4
# ========================================

GAMMA = 1.4
R_GAS = 287.0

def f_mach(t):
    t_arr = asarray(t, dtype=float)
    h = 300.0 * t_arr
    T = interp(h, h_atm, T_atm)
    a = sqrt(GAMMA * R_GAS * T)
    v = 800.0 * sin(pi * t_arr / 60.0) * exp(-0.02 * t_arr)
    res = (v / a)
    return float(res) if ndim(t) == 0 else res
def hacer_f_objetivo(mach_objetivo = 1.2):
    def f_objetivo(t):
        return f_mach(t) - mach_objetivo
    return f_objetivo

def apartado_4():
    
    f_12 = hacer_f_objetivo()
    t0 = t_vuelo[argmin(abs(f_12(t_vuelo)))]
    mach_t = f_mach(t_vuelo)
    mach_crítico = my_Newton(f_12, t0)

    print(f"[Apartado 4] La velocidad mach crítica se alcanza en el segundo{mach_crítico: .2f}")
    return t_vuelo, mach_t, t0

# ========================================
# APARTADO 5
# ========================================

def apartado_5():
    dt = t_vuelo[1] - t_vuelo[0]
    a_long_centrados = my_3ptos_centrados(v_vuelo, dt)
    a_long_np = numpy_derivation(v_vuelo, t_vuelo)
    print(f"[Apartado 5] Aceleración longitudinal máxima: {max(a_long_centrados):.2f} m/s²")
    return t_vuelo, a_long_centrados

# ========================================
# APARTADO 6
# ========================================

def apartado_6():
    dt = t_vuelo[1] - t_vuelo[0]
    h_trapecio = my_trapecio(v_vuelo, dt)
    h_simpson = my_simpson(v_vuelo, dt)
    print(f"[Apartado 6] Altitud al apogeo (Trapecio): {h_trapecio:.2f} m | (Simpson): {h_simpson:.2f} m")
    return h_trapecio

if __name__ == "__main__":
  apartado_1()
  apartado_2()
  apartado_3()
  apartado_4()
  apartado_5()
  apartado_6()
