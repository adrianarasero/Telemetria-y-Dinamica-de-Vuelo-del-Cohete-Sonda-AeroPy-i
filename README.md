# Grupo 8.  Telemetría y Dinámica de Vuelo del Cohete Sonda “AeroPy-I”

## Integrantes del grupo: 
- Adriana Rasero Repilado
- Loreto Pérez Cantó
- Luis Quintilla Teruel
- Miguel Rodríguez Lombardero



## Descripción del proyecto

Este proyecto consiste en el desarrollo de un dashboard interactivo para analizar los datos de telemetría de un cohete sonda, **AeroPy-I**. Mediante la aplicación de diferentes métodos numéricos, se procesan datos experimentales para estudiar distintos parámetros relacionados con su comportamiento durante el vuelo.

## Apartados del proyecto

El programa incluye seis análisis principales:

1. **Balance de masas:** cálculo de las reacciones en los apoyos mediante el método de Gauss.
2. **Calibración del motor:** ajuste lineal de los datos de voltaje y fuerza.
3. **Perfil atmosférico:** interpolación de la temperatura en función de la altitud.
4. **Régimen transónico:** cálculo del instante en el que se alcanza un número de Mach determinado.
5. **Acelerómetro virtual:** cálculo de la aceleración mediante derivación numérica.
6. **Altitud de apogeo:** integración numérica de la velocidad mediante las reglas del trapecio y Simpson.

## Estructura del proyecto

- `mymath.py`: implementación de funciones y métodos numéricos propios.
- `physics.py`: desarrollo de los cálculos físicos de los seis apartados.
- `gui.py`: creación del dashboard interactivo mediante Matplotlib.
- `main.py`: archivo principal para ejecutar el programa.
- `Test_mymath.py`: pruebas de comprobación de los métodos numéricos.
- `presentación`: enlace a la presentación de apoyo para la exposición oral

## Requisitos

Librerías necesarias:

- NumPy
- SciPy
- Matplotlib


## Ejecución

Para iniciar el dashboard, ejecutar:

```bash
python main.py
```

La interfaz permite seleccionar los distintos apartados mediante botones de navegación y modificar el Mach crítico mediante un control deslizante.

