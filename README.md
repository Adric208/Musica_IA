# IA Musical

Aplicación de inteligencia artificial para reconocer y reproducir las notas musicales DO, RE, MI, FA, SOL, LA y SI mediante gestos de la mano, utilizando YOLO26n y visión por computadora.

## Requisitos

- Windows.
- Python 3.14.
- Cámara web.
- GPU NVIDIA compatible con CUDA para el entrenamiento.
- Conexión a internet para instalar las dependencias.

## Instalación

Desde la carpeta principal del proyecto, ejecutar:

```powershell
py -3.14 instalador_dependencias.py
```

## Ejecución

```powershell
py -3.14 reconocer_notas.py
```

La aplicación utiliza los pesos entrenados `best.pt` almacenados en la carpeta `resultados`. No requiere compilación ni realizar nuevamente el entrenamiento.

## Entrenamiento y evaluación

```powershell
py -3.14 capturar_manos.py
py -3.14 contar_manos.py
py -3.14 revisar_manos.py
py -3.14 preparar_manos.py
py -3.14 entrenar_modelo.py
py -3.14 evaluar_modelo.py
```

## Análisis del modelo

```powershell
py -3.14 analizar_modelo.py
py -3.14 ver_convoluciones.py
```

## Licencias y atribuciones

| Recurso                               |        Licencia        |
|---------------------------------------|------------------------|
| Ultralytics YOLO26                    | AGPL-3.0               |
| MediaPipe y Hand Landmarker oficial   | Apache-2.0             |
| OpenCV                                | Apache-2.0             |
| PyTorch y TorchVision                 | BSD                    |
| NumPy y Pandas                        | BSD-3-Clause           |
| Pillow                                | MIT-CMU                |
| Matplotlib                            | Licencia basada en PSF |
| PyYAML                                | MIT                    |
| cv2-enumerate-cameras                 | MIT                    |

El código y el dataset fueron desarrollados por los integrantes del equipo. Los recursos de terceros y los modelos derivados están sujetos a sus respectivas licencias.