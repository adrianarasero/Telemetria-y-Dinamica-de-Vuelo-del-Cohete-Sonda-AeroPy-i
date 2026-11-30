
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

import physics_corregido as physics


def lanzar_dashboard():
    """Construye y muestra el dashboard interactivo."""
    # Cálculos base
    reacciones = physics.apartado_1()
    pendiente, ordenada = physics.apartado_2()
    h_t, T_t = physics.apartado_3_sin_impresion()
    t_mach, mach_t, _ = physics.apartado_4(mach_critico=1.2)
    t_acc, aceleracion = physics.apartado_5()
    altura = physics.apartado_6()

    # Datos auxiliares
    fuerza_ajustada = pendiente * physics.voltaje_sensor + ordenada

    fig = plt.figure(figsize=(13, 7.5))
    fig.canvas.manager.set_window_title("AeroPy-I | Dashboard de telemetría")

    # Eje principal y controles dentro de la misma figura
    ax = fig.add_axes([0.29, 0.14, 0.67, 0.76])
    ax_radio = fig.add_axes([0.035, 0.40, 0.21, 0.40])
    ax_slider = fig.add_axes([0.34, 0.055, 0.52, 0.035])

    fig.suptitle("AeroPy-I | Análisis de telemetría y dinámica de vuelo",
                 fontsize=15, fontweight="bold")

    opciones = [
        "1. Balance de masas",
        "2. Calibración del motor",
        "3. Perfil atmosférico",
        "4. Número de Mach",
        "5. Aceleración",
        "6. Altitud integrada",
    ]
    radio = RadioButtons(ax_radio, opciones, active=0)
    ax_radio.set_title("Apartados", fontsize=11, pad=12)

    slider = Slider(
        ax=ax_slider,
        label="Mach crítico",
        valmin=0.8,
        valmax=2.5,
        valinit=1.2,
        valstep=0.01,
    )

    # Texto de resultado, dentro de la misma ventana
    resultado_texto = fig.text(
        0.30, 0.91, "",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85)
    )

    def dibujar(apartado):
        ax.clear()
        ax.grid(True, alpha=0.3)

        if apartado == opciones[0]:
            posiciones = np.arange(3)
            ax.bar(posiciones, reacciones)
            ax.set_xticks(posiciones, ["Apoyo 1", "Apoyo 2", "Apoyo 3"])
            ax.set_ylabel("Reacción [N]")
            ax.set_title("Apartado 1 | Reacciones en los apoyos")
            texto = (
                f"R1 = {reacciones[0]:.2f} N   |   "
                f"R2 = {reacciones[1]:.2f} N   |   "
                f"R3 = {reacciones[2]:.2f} N"
            )

        elif apartado == opciones[1]:
            ax.scatter(physics.voltaje_sensor, physics.fuerza_real,
                       label="Datos experimentales")
            v_linea = np.linspace(physics.voltaje_sensor.min(),
                                  physics.voltaje_sensor.max(), 200)
            ax.plot(v_linea, pendiente * v_linea + ordenada,
                    label="Ajuste lineal")
            ax.set_xlabel("Voltaje [V]")
            ax.set_ylabel("Fuerza [kN]")
            ax.set_title("Apartado 2 | Calibración del sensor")
            ax.legend()
            texto = f"F(V) = {pendiente:.4f}·V + ({ordenada:.4f})"

        elif apartado == opciones[2]:
            ax.plot(h_t, T_t, label="Temperatura interpolada")
            ax.scatter(physics.h_atm, physics.T_atm,
                       color="red", label="Datos atmosféricos")
            ax.set_xlabel("Altitud [m]")
            ax.set_ylabel("Temperatura [K]")
            ax.set_title("Apartado 3 | Perfil de temperatura")
            ax.legend()
            texto = f"Temperatura media = {np.mean(T_t):.2f} K"

        elif apartado == opciones[3]:
            mach_objetivo = slider.val
            ax.plot(t_mach, mach_t, label="Mach calculado")
            ax.axhline(mach_objetivo, linestyle="--",
                       label=f"Mach crítico = {mach_objetivo:.2f}")
            tc = physics.my_find_crossing(t_mach, mach_t, mach_objetivo)
            if np.isfinite(tc):
                ax.axvline(tc, linestyle=":", label=f"Primer cruce: {tc:.2f} s")
                texto = f"Mach máximo = {np.max(mach_t):.3f}   |   Primer cruce = {tc:.3f} s"
            else:
                texto = f"Mach máximo = {np.max(mach_t):.3f}   |   No alcanza {mach_objetivo:.2f}"
            ax.set_xlabel("Tiempo [s]")
            ax.set_ylabel("Número de Mach [-]")
            ax.set_title("Apartado 4 | Búsqueda del régimen transónico")
            ax.legend()

        elif apartado == opciones[4]:
            ax.plot(t_acc, aceleracion, label="Aceleración longitudinal")
            ax.axhline(0, linewidth=0.8)
            ax.set_xlabel("Tiempo [s]")
            ax.set_ylabel("Aceleración [m/s²]")
            ax.set_title("Apartado 5 | Acelerómetro virtual")
            indice = int(np.argmax(aceleracion))
            texto = (
                f"Aceleración máxima = {aceleracion[indice]:.3f} m/s²"
                f"   |   Tiempo = {t_acc[indice]:.3f} s"
            )
            ax.legend()

        else:
            ax.plot(physics.t_vuelo, physics.v_vuelo,
                    label="Velocidad medida")
            ax.fill_between(physics.t_vuelo, physics.v_vuelo, alpha=0.2)
            ax.set_xlabel("Tiempo [s]")
            ax.set_ylabel("Velocidad [m/s]")
            ax.set_title("Apartado 6 | Integración de la velocidad")
            texto = f"Altitud integrada entre 0 y 60 s = {altura:.2f} m"
            ax.legend()

        resultado_texto.set_text(texto)
        fig.canvas.draw_idle()

    def al_cambiar_apartado(etiqueta):
        dibujar(etiqueta)

    def al_cambiar_slider(_valor):
        if radio.value_selected == opciones[3]:
            dibujar(opciones[3])

    radio.on_clicked(al_cambiar_apartado)
    slider.on_changed(al_cambiar_slider)

    dibujar(opciones[0])
    plt.show()


if __name__ == "__main__":
    lanzar_dashboard()
