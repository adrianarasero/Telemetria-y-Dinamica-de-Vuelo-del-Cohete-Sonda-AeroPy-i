import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import physics


def lanzar_dashboard():
    """Construye y muestra el dashboard interactivo."""
    # Cálculos base
    reacciones = physics.apartado_1()
    pendiente, ordenada = physics.apartado_2()
    h_t, T_t = physics.apartado_3()
    t_mach, mach_t, t0 = physics.apartado_4()
    t_acc, aceleracion = physics.apartado_5()
    altura = physics.apartado_6()

    # Datos auxiliares
    fuerza_ajustada = pendiente * physics.voltaje_sensor + ordenada

    fig = plt.figure(figsize=(13, 7.5))
    fig.canvas.manager.set_window_title("AeroPy-I | Dashboard de telemetría")

    # Eje principal y controles dentro de la misma figura
    ax = fig.add_axes([0.305, 0.14, 0.655, 0.70])
    ax_radio = fig.add_axes([0.035, 0.40, 0.21, 0.40])
    ax_slider = fig.add_axes([0.34, 0.040, 0.51, 0.035])

    fig.suptitle("AeroPy-I | ANÁLISIS DE TELEMETRÍA Y DINÁMICA DE VUELO",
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

    mach_max = float(np.max(mach_t))

    slider = Slider(
        ax=ax_slider,
        label="Mach crítico",
        valmin=0.0,
        valmax=mach_max,
        valinit=min(1.2, mach_max),
        valstep=0.01,
    )

    # Texto de resultado, dentro de la misma ventana
    resultado_texto = fig.text(
        0.305, 0.895, "",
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
            texto = f"Temperatura mínima = {np.min(T_t):.2f} K"

        elif apartado == opciones[3]:
          
            mach_objetivo = slider.val
            ax.plot(t_mach, mach_t, label="Mach calculado")

            idx_max = int(np.argmax(mach_t))
            t_subida = t_mach[: idx_max + 1]
            m_subida = mach_t[: idx_max + 1]
            t_pico = float(t_subida[-1])

            ax.hlines(
                mach_objetivo,
                xmin=float(t_subida[0]),
                xmax=t_pico,
                linestyles="--",
                label=f"Mach crítico = {mach_objetivo:.2f}",
            )

            f_obj = physics.hacer_f_objetivo(mach_objetivo)

            if mach_objetivo <= 0.0:
                tc = float(t_subida[0])
            elif mach_objetivo <= float(np.max(m_subida)):
                t0_subida = float(
                    t_subida[np.argmin(np.abs(m_subida - mach_objetivo))]
                )
                tc = float(physics.my_Newton(f_obj, t0_subida))
            else:
                tc = np.nan

            if np.isfinite(tc) and (t_subida[0] <= tc <= t_pico):
                ax.vlines(
                    tc,
                    ymin=0.0,
                    ymax=float(np.max(mach_t)),
                    linestyles=":",
                    label=f"Primer cruce: {tc:.2f} s",
                )
                texto = (
                    f"Mach máximo = {np.max(mach_t):.3f}   |   "
                    f"Primer cruce = {tc:.3f} s"
                    )
            else:
                texto = (
                f"Mach máximo = {np.max(mach_t):.3f}   |   "
                f"No alcanza {mach_objetivo:.2f}"
            )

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
            ax.fill_between(physics.t_vuelo, physics.v_vuelo, alpha=0.5)
            ax.set_xlabel("Tiempo [s]")
            ax.set_ylabel("Velocidad [m/s]")
            ax.set_title("Apartado 6 | Integración de la velocidad")
            texto = f"Altitud integrada entre 0 y 60 s = {altura:.2f} m"
            ax.legend()

        resultado_texto.set_text(texto)
        
        es_mach = apartado == opciones[3]
        ax_slider.set_visible(es_mach)
        slider.eventson = es_mach
        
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
