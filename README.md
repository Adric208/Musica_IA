# IA Musical 

### Reconocimiento de notas musicales con gestos de la mano

Este proyecto busca reconocer **DO, RE, MI, FA, SOL, LA y SI** a partir de gestos de la mano frente a una cámara. Primero reunimos fotografías y entrenamos una inteligencia artificial; después usamos ese modelo para identificar las notas en tiempo real y reproducir su sonido.

## 1. ¿Cómo funciona?

El proyecto tiene tres etapas:

1. **Captura:** la cámara muestra la mano y MediaPipe dibuja los puntos y un recuadro. Al pulsar una tecla, se guarda una fotografía limpia y su etiqueta.
2. **Entrenamiento:** organizamos las fotografías y ajustamos un modelo YOLO preentrenado para que aprenda a distinguir las siete notas.
3. **Reconocimiento:** el modelo observa la cámara, muestra la nota detectada y reproduce un sonido cuando identifica un cambio de nota.

**MediaPipe y YOLO cumplen tareas diferentes:** MediaPipe nos ayuda a localizar y etiquetar la mano al reunir imágenes; YOLO es la red neuronal que entrenamos para reconocer los gestos musicales.

## 2. Antes de comenzar

Necesitamos una computadora con **Windows**, **Python 3.14**, una webcam y los archivos del proyecto en una misma carpeta. Para entrenar con GPU usamos una tarjeta NVIDIA y PyTorch con CUDA disponible.
También necesitamos `hand_landmarker.task` junto a `capturar_manos.py`. Es el modelo que usa MediaPipe para localizar los puntos de la mano.


## 3. ¿Qué hace cada programa y cómo se utiliza?

### `elegir_camara.py` — Seleccionar cámara e integrante

**Funcionalidad:** muestra las cámaras disponibles y una vista previa. También permite elegir quién está trabajando: **Hazel, Ivan o Adrian**.

**Uso:** normalmente **no hace falta ejecutarlo aparte**. Se abre automáticamente al iniciar `capturar_manos.py` y `reconocer_notas.py`. Hay que seleccionar una cámara que sí muestre video y elegir un integrante para continuar.

### `capturar_manos.py` — Tomar fotografías y crear etiquetas

**Funcionalidad:** usa MediaPipe para localizar la mano, mostrar sus puntos y calcular el recuadro que se guardará como anotación de YOLO. La fotografía se guarda **sin los puntos ni el rectángulo dibujados**; esa información va en un archivo `.txt`.

1. Elegimos la cámara y nuestro nombre.
2. Colocamos una mano frente a la cámara y hacemos el gesto de la nota.
3. Pulsamos la tecla correspondiente para guardar la imagen.
4. Repetimos, cambiando posiciones, distancias, iluminación y fondo.

| Tecla | Qué guarda |
|---|---|
| `1` | DO |
| `2` | RE |
| `3` | MI |
| `4` | FA |
| `5` | SOL |
| `6` | LA |
| `7` | SI |
| `0` | Fondo sin mano visible |
| `Esc` | Salir |

El programa guarda las fotografías en `manos/images` y sus anotaciones en `manos/labels`.

### Nombres de las imágenes y etiquetas

Se aceptan cuatro formas de nombrar las fotografías de cada nota:

```text
do_001.jpg            # No tiene nombre de nadie porque fueron las primeras fotos antes de añadir una funcion que agregaba el nombre de quien las toma
do_hazel_001.jpg
do_ivan_001.jpg
do_adrian_001.jpg
```


Cada `.jpg` debe tener un `.txt` con el **mismo nombre base**. Por ejemplo, `do_adrian_001.jpg` corresponde a `do_adrian_001.txt`.

Las clases de YOLO **no cambian según la persona**:

| Clase | Nota |
|---|---|
| `0` | DO |
| `1` | RE |
| `2` | MI |
| `3` | FA |
| `4` | SOL |
| `5` | LA |
| `6` | SI |

Un archivo `.txt` de una imagen con mano contiene la clase y cuatro coordenadas normalizadas del recuadro: `clase centro_x centro_y ancho alto`.


### `contar_manos.py` — Contar y revisar las cantidades

**Funcionalidad:** cuenta las fotografías por nota y participante, incluye las antiguas y avisa si alguna etiqueta falta o tiene problemas básicos de formato.



### `revisar_manos.py` — Ver si las etiquetas están bien

**Funcionalidad:** abre las imágenes guardadas y dibuja el recuadro a partir de las coordenadas del `.txt`. Así comprobamos que la nota sea correcta y que el rectángulo rodee la mano.


- `D`: siguiente fotografía.
- `A`: fotografía anterior.
- `Esc`: salir.

La revisión es visual; no modifica la imagen original.


### `preparar_manos.py` — Organizar el dataset

**Funcionalidad:** revisa los nombres y las etiquetas, detecta archivos idénticos y copia las fotografías a una estructura compatible con YOLO:

- `train`: imágenes para que el modelo aprenda.
- `val`: imágenes para observar cómo va aprendiendo.
- `test`: imágenes independientes para comprobar el resultado final.

También genera `datos_yolo/datos.yaml`, donde aparecen las siete clases.

**Uso, solo cuando necesitemos preparar el dataset:**



**En nuestro caso, este paso ya se realizó.** La carpeta `datos_yolo` ya existe, así que no necesitamos repetirlo antes de entrenar. Además, el programa **se detiene si encuentra esa carpeta** para evitar sobrescribirla. Si alguna vez decidimos reconstruir el dataset, primero debemos respaldar `datos_yolo` y cambiarle el nombre o retirarla de la carpeta del proyecto.

La distribución automática entre `train` y `val` es **provisional**: las imágenes consecutivas pueden parecerse mucho. Para la evaluación final debemos evitar mezclar fotografías casi idénticas entre los distintos conjuntos.

### `entrenar_modelo.py` — Entrenar la inteligencia artificial

**Funcionalidad:** carga el modelo preentrenado `yolo26n.pt` y lo ajusta con nuestras fotografías. Este proceso se llama **fine-tuning**: el modelo aprovecha lo que ya aprendió y se especializa en los siete gestos musicales.



El programa comprueba que todas las notas tengan datos de entrenamiento y validación y que CUDA esté disponible. Después inicia el entrenamiento con un máximo de **50 épocas**, imágenes de **512 × 512** y lotes de **16**.

Al finalizar, los archivos se guardan en `resultados/notas/`. Si ya existe un entrenamiento anterior, Ultralytics puede crear otra carpeta, como `resultados/notas2/`.

Los archivos más importantes son:

- `best.pt`: pesos del mejor modelo encontrado durante el entrenamiento.
- `last.pt`: pesos de la última época.
- `results.csv`: métricas registradas durante el entrenamiento.
- Gráficas: ayudan a entender si el modelo está mejorando.

No debemos borrar estas evidencias: nos servirán para el reporte del proyecto.

### `evaluar_modelo.py` — Medir qué tan bien aprendió

**Funcionalidad:** utiliza el modelo entrenado para calcular **precision, recall, mAP@0.5 y mAP@0.5:0.95**, además de resultados por nota.


**Uso con el conjunto de prueba final:**

```powershell
py -3.14 evaluar_modelo.py --test
```

Para ejecutar `--test` hacen falta **al menos 10 fotografías independientes por cada nota** dentro de `datos_yolo/test`, con sus imágenes y etiquetas. Deben tomarse en una sesión diferente, no reutilizarse para entrenar y no emplearse para elegir ajustes del modelo.

Como `datos_yolo` ya está preparado, cuando reunamos esas fotos podemos guardar una copia en `pruebas_nuevas/images` y `pruebas_nuevas/labels`, y copiar las mismas parejas de archivos a `datos_yolo/test/images` y `datos_yolo/test/labels`, sin modificar `train` ni `val`.

### `reconocer_notas.py` — Reconocer las notas en tiempo real

**Funcionalidad:** carga automáticamente el archivo `best.pt` más reciente de las carpetas `resultados/notas*`, abre la cámara y utiliza YOLO para detectar la nota, dibujar el recuadro y mostrar la confianza y los FPS.

Cuando reconoce un cambio de nota suficientemente estable, reproduce su sonido. Los tonos se generan localmente en archivos `.wav`, dentro de la carpeta `sonidos`.

1. Debe existir antes un entrenamiento con `best.pt`.
2. Elegimos cámara e integrante en la ventana inicial. El nombre elegido **no cambia las predicciones**.
3. Mostramos la mano y cambiamos de gesto para probar el reconocimiento.

| Tecla | Acción |
|---|---|
| `M` | Activar o silenciar los sonidos |
| `+` | Subir el umbral mínimo de confianza |
| `-` | Bajar el umbral mínimo de confianza |
| `Esc` | Cerrar el programa |

El programa usa una pequeña estabilización de varios fotogramas para reducir cambios falsos de nota. Muestra una advertencia si los FPS bajan de **20**, pero alcanzar esa velocidad depende del rendimiento real de la computadora.

## 4. Orden recomendado para trabajar

Si vamos a comenzar desde la captura:

```text
1. capturar_manos.py   → Reunir fotografías
2. contar_manos.py     → Revisar cantidades y errores
3. revisar_manos.py    → Comprobar recuadros y notas
4. preparar_manos.py   → Crear datos_yolo (solo si todavía no existe)
5. entrenar_modelo.py  → Entrenar el detector YOLO
6. evaluar_modelo.py   → Revisar las métricas de validación
7. reconocer_notas.py  → Probar la webcam y los sonidos
8. evaluar_modelo.py --test → Evaluación final con fotos independientes
```

**Si ya tenemos `datos_yolo` preparado**, podemos empezar directamente con `entrenar_modelo.py`.
