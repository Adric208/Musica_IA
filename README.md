# IA Musical

### Reconocimiento de notas musicales mediante gestos de la mano

Este proyecto nació de una idea sencilla: **hacer una nota musical con la mano y que la computadora la reconozca y la reproduzca**. Trabajamos con siete gestos, uno para cada nota: **DO, RE, MI, FA, SOL, LA y SI**.

Para conseguirlo, tomamos nuestras propias fotografías, las etiquetamos y entrenamos un detector de inteligencia artificial. Después utilizamos el modelo entrenado con una cámara, para reconocer los gestos en tiempo real sin tener que presionar una tecla por cada nota.

El proyecto lo desarrollamos **Hazel, Ivan y Adrian**. Cada integrante puede aportar fotografías desde su computadora; los archivos se identifican por nombre para poder reunirlos sin confundir las etiquetas.

## 1. ¿Cómo funciona el proyecto?

El trabajo se divide en tres etapas:

1. **Captura de imágenes.** Abrimos la cámara y mostramos la mano. MediaPipe encuentra sus puntos principales y calcula un rectángulo que la rodea. Cuando indicamos qué nota estamos haciendo, guardamos la fotografía y su etiqueta.
2. **Entrenamiento.** Preparamos las imágenes para YOLO y entrenamos el modelo para que aprenda a relacionar las formas de la mano con las siete notas musicales.
3. **Reconocimiento en vivo.** La cámara envía nuevas imágenes al modelo. YOLO predice la nota, su nivel de confianza y la ubicación de la mano. Si reconoce un cambio de nota de manera estable, el programa reproduce el sonido correspondiente.

**MediaPipe y YOLO no hacen lo mismo.** MediaPipe nos ayuda a localizar la mano mientras construimos el dataset. **YOLO es el modelo que entrenamos** para distinguir los gestos musicales. OpenCV se encarga de trabajar con la cámara y mostrar los resultados.

El recorrido general es:

```text
Cámara → MediaPipe → Fotografías y etiquetas
                         ↓
                 Preparación del dataset
                         ↓
                  Entrenamiento YOLO
                         ↓
                      best.pt
                         ↓
          Cámara → Reconocimiento → Sonido
```

## 2. Antes de comenzar

Necesitamos una computadora con **Windows, Python 3.14 y una webcam**. Para entrenar más rápido utilizamos una GPU NVIDIA compatible con CUDA. En nuestro caso, el entrenamiento está pensado para la RTX 3060, aunque el modelo también puede utilizarse en otro equipo compatible.

### Instalación de dependencias

Para preparar una computadora nueva, incluimos `instalador_dependencias.py`. Solo hace falta ejecutarlo una vez desde la carpeta del proyecto:

```powershell
py -3.14 instalador_dependencias.py
```

El programa comprueba qué bibliotecas ya están instaladas y agrega las que faltan. Instala PyTorch y TorchVision según el equipo: intenta usar CUDA si detecta una tarjeta NVIDIA o instala la versión para CPU si no la encuentra. Al terminar muestra las versiones y comprueba si PyTorch reconoce CUDA. **Necesita conexión a internet para descargar lo que falte.**

Las bibliotecas principales son:

| Biblioteca | Para qué la usamos |
|---|---|
| `opencv-python` | Leer la webcam y mostrar el video. |
| `mediapipe` | Localizar la mano y sus puntos de referencia. |
| `ultralytics` | Cargar, entrenar y utilizar YOLO. |
| `torch` y `torchvision` | Ejecutar las operaciones de aprendizaje profundo; utilizar CUDA cuando está disponible. |
| `pillow` | Mostrar las vistas previas de las cámaras. |
| `cv2-enumerate-cameras` | Encontrar las cámaras conectadas al equipo. |
| `numpy` | Trabajar con imágenes y arreglos numéricos. |
| `matplotlib`, `pandas` y `pyyaml` | Gráficas, datos y configuración del modelo. |

`tkinter`, `winsound`, `pathlib`, `json` y otras bibliotecas estándar ya vienen con Python y no requieren `pip install`. Si la computadora no tiene una GPU compatible con CUDA, podrá ejecutar parte del proyecto en CPU, aunque el entrenamiento actual está configurado para utilizar una GPU NVIDIA.

También necesitamos el archivo **`hand_landmarker.task`** en la carpeta principal. Es el modelo que utiliza MediaPipe para encontrar los puntos de la mano.

Si usamos NVIDIA Broadcast para eliminar el fondo, podemos enviar su imagen a **OBS** y seleccionar **OBS Virtual Camera** desde nuestro programa. También podemos trabajar directamente con una webcam física.

## 3. Archivos y carpetas del proyecto

La estructura principal es la siguiente. Algunas carpetas aparecen después de ejecutar los programas:

```text
Musica_IA/
    instalador_dependencias.py
    elegir_camara.py
    capturar_manos.py
    contar_manos.py
    revisar_manos.py
    preparar_manos.py
    entrenar_modelo.py
    evaluar_modelo.py
    reconocer_notas.py
    analizar_modelo.py
    ver_convoluciones.py
    hand_landmarker.task
    manos/
        images/
        labels/
    datos_yolo/
    resultados/
    pruebas_nuevas/
    sonidos/
```

La carpeta **`manos` guarda nuestras fotografías originales**. Es importante conservarla, incluso después de preparar los datos o terminar un entrenamiento.

## 4. ¿Qué hace cada programa y cómo se utiliza?

### `instalador_dependencias.py` — Instalar lo necesario

**Funcionalidad.** Instala las bibliotecas de Python que utilizan los programas, evita volver a instalar paquetes que ya funcionan y comprueba si la GPU está disponible para PyTorch. No modifica las fotografías, etiquetas ni modelos entrenados.

**Uso:**

```powershell
py -3.14 instalador_dependencias.py
```

Se ejecuta al preparar una computadora por primera vez o cuando faltan bibliotecas. Después podemos abrir los demás programas normalmente.

### `elegir_camara.py` — Elegir la cámara y al integrante

**Funcionalidad.** Abre una ventana con las cámaras disponibles y una vista previa. En la captura también permite seleccionar quién está trabajando: **Hazel, Ivan o Adrian**.

**Uso.** Normalmente no tenemos que abrir este archivo por separado. Se utiliza desde los programas que necesitan la cámara. Elegimos una cámara que muestre imagen y, cuando corresponda, nuestro nombre antes de continuar.

### `capturar_manos.py` — Tomar las fotografías

**Funcionalidad.** Abre la cámara, utiliza MediaPipe para ubicar la mano y muestra sus 21 puntos de referencia. Con esos puntos calcula el recuadro que servirá como etiqueta para YOLO.

La fotografía se guarda **limpia, sin los puntos ni las líneas dibujadas**. El recuadro y la clase musical se guardan por separado en un archivo `.txt`.

**Uso:**

```powershell
py -3.14 capturar_manos.py
```

Primero elegimos la cámara y el integrante. Luego hacemos el gesto correspondiente y presionamos la tecla de la nota. Conviene tomar fotografías con distintas posiciones, distancias, fondos e iluminación para que la red no aprenda solamente una situación.

| Tecla | Acción |
|---|---|
| `1` | Guardar DO |
| `2` | Guardar RE |
| `3` | Guardar MI |
| `4` | Guardar FA |
| `5` | Guardar SOL |
| `6` | Guardar LA |
| `7` | Guardar SI |
| `0` | Guardar una imagen de fondo, sin mano visible |
| `Esc` | Salir |

Las fotografías van a `manos/images` y sus etiquetas a `manos/labels`.

Para capturar una sesión independiente de evaluación, usamos:

```powershell
py -3.14 capturar_manos.py --test
```

En este modo, las fotografías y etiquetas se guardan directamente en `pruebas_nuevas/images` y `pruebas_nuevas/labels`. Los nombres se eligen evitando los que ya existen en entrenamiento, validación o prueba.

#### Cómo se nombran las fotografías

Aceptamos tanto las imágenes originales como las capturadas por los tres integrantes:

```text
do_001.jpg         → Fotografía anterior, sin integrante indicado
do_hazel_001.jpg   → Fotografía de Hazel
do_ivan_001.jpg    → Fotografía de Ivan
do_adrian_001.jpg  → Fotografía de Adrian
```

Cada fotografía debe tener una etiqueta con **el mismo nombre, pero terminada en `.txt`**. Por ejemplo, `do_adrian_001.jpg` se relaciona con `do_adrian_001.txt`.

Los nombres sirven para identificar quién tomó la foto; **no cambian las clases de YOLO**:

| Número de clase | Nota |
|---|---|
| `0` | DO |
| `1` | RE |
| `2` | MI |
| `3` | FA |
| `4` | SOL |
| `5` | LA |
| `6` | SI |

Una etiqueta de YOLO tiene cinco valores:

```text
1 0.445312 0.397917 0.281250 0.433333
```

El primero es la clase; los siguientes indican el **centro horizontal, centro vertical, ancho y alto** del recuadro. Las coordenadas están normalizadas entre 0 y 1. En este ejemplo, la clase `1` corresponde a RE.

### `contar_manos.py` — Saber cuántas fotos tenemos

**Funcionalidad.** Cuenta las fotografías por nota y por integrante. También revisa que tengan su etiqueta correspondiente y que el archivo tenga un formato válido.

**Uso:**

```powershell
py -3.14 contar_manos.py
```

Nos ayuda a descubrir si faltan fotografías de alguna nota o si algún archivo necesita revisión. Es recomendable ejecutarlo después de reunir nuevas imágenes del equipo.

### `revisar_manos.py` — Comprobar las etiquetas

**Funcionalidad.** Abre nuestras fotos y dibuja el rectángulo leyendo las coordenadas del `.txt`. Así verificamos que el recuadro rodee la mano y que el gesto corresponda a la nota indicada.

**Uso:**

```powershell
py -3.14 revisar_manos.py
```

Usamos `D` para pasar a la siguiente fotografía, `A` para regresar y `Esc` para salir. El programa **solo muestra los recuadros; no modifica las fotografías**.

### `preparar_manos.py` — Preparar las imágenes para YOLO

**Funcionalidad.** Revisa los archivos y los organiza para el entrenamiento. Genera la carpeta `datos_yolo` y un archivo `datos.yaml` con las siete clases.

Los datos se dividen en:

| Conjunto | Para qué sirve |
|---|---|
| `train` | Imágenes con las que la red aprende. |
| `val` | Imágenes para comprobar su avance durante el entrenamiento. |
| `test` | Imágenes independientes que reservamos para la evaluación final. |

**Uso:**

```powershell
py -3.14 preparar_manos.py
```

**Estamos usando la versión incremental:** si ya tenemos `datos_yolo`, el programa conserva el registro de fotografías procesadas y agrega o actualiza los archivos necesarios, sin tener que reconstruir todo cada vez. Si no hemos tomado fotografías nuevas, no hace falta volver a ejecutarlo.

La separación automática entre entrenamiento y validación es una primera organización. Para evaluar correctamente el modelo hay que evitar que imágenes prácticamente iguales, especialmente fotogramas consecutivos, terminen en conjuntos distintos.

### `entrenar_modelo.py` — Enseñar las notas a YOLO

**Funcionalidad.** Carga una red YOLO y utiliza las fotografías de `train` para ajustar sus parámetros. Al comenzar con `yolo26n.pt`, usamos pesos preentrenados y después los adaptamos a nuestros siete gestos mediante **fine-tuning**.

Esto no significa que YOLO ya conozca nuestras notas. Tiene conocimientos visuales generales, pero aprende la relación entre los gestos y DO, RE, MI, FA, SOL, LA y SI durante nuestro entrenamiento.

**Uso:**

```powershell
py -3.14 entrenar_modelo.py
```

La configuración inicial utiliza **hasta 50 épocas**, imágenes de **512 × 512 píxeles** y lotes de **16 imágenes**. En la computadora de entrenamiento se utiliza CUDA para aprovechar la GPU NVIDIA.

En la versión incremental, si el dataset no cambió podemos evitar otro entrenamiento innecesario. Cuando incorporamos imágenes nuevas, podemos seguir ajustando el modelo a partir de los pesos entrenados anteriormente. **Eso no significa que YOLO deje de procesar las fotografías antiguas:** sigue necesitándolas para mantener lo aprendido.

Al entrenar, Ultralytics guarda resultados en una carpeta dentro de `resultados`, por ejemplo `resultados/notas` o `resultados/notas2`.

| Archivo | Qué contiene |
|---|---|
| `best.pt` | Los pesos seleccionados como mejores durante el entrenamiento. |
| `last.pt` | El estado guardado al terminar la última época. |
| `results.csv` | Las pérdidas y métricas registradas por época. |
| Gráficas | Imágenes que ayudan a ver cómo evolucionó el aprendizaje. |

Estos archivos son importantes para explicar y demostrar el entrenamiento, así que debemos conservarlos.

### `evaluar_modelo.py` — Medir qué tan bien reconoce las notas

**Funcionalidad.** Comprueba el rendimiento del detector con métricas como **precision, recall, mAP@0.5 y mAP@0.5:0.95**. También permite revisar resultados por nota.

**Uso para revisar la validación:**

```powershell
py -3.14 evaluar_modelo.py
```

**Uso para la prueba independiente:**

```powershell
py -3.14 evaluar_modelo.py --test
```

Para la evaluación final necesitamos **al menos 10 fotografías nuevas por cada nota** que no se hayan utilizado en entrenamiento ni validación. Las capturamos en otra sesión con `py -3.14 capturar_manos.py --test` y después ejecutamos `py -3.14 preparar_manos.py` para incorporarlas a `datos_yolo/test`, manteniéndolas fuera de `train` y `val`.

Las imágenes de prueba deben venir de otra sesión o de condiciones suficientemente diferentes. No deben usarse para decidir cambios de hiperparámetros: su finalidad es medir el resultado final del modelo.

### `reconocer_notas.py` — Reconocer y reproducir notas en tiempo real

**Funcionalidad.** Carga el `best.pt` entrenado, abre la cámara y usa YOLO para identificar la nota, mostrar su confianza y dibujar el recuadro de la mano. También muestra los FPS del programa.

Cuando el gesto cambia y la nueva nota se mantiene durante varios fotogramas, reproduce el sonido correspondiente. Los sonidos se generan localmente como archivos `.wav` en la carpeta `sonidos`.

**Uso:**

```powershell
py -3.14 reconocer_notas.py
```

Primero debemos tener un modelo entrenado. Después seleccionamos la cámara y hacemos los distintos gestos para comprobar el reconocimiento.

| Tecla | Acción |
|---|---|
| `M` | Activar o silenciar el sonido. |
| `+` | Aumentar la confianza mínima exigida. |
| `-` | Disminuir la confianza mínima exigida. |
| `Esc` | Cerrar el programa. |

La **confianza** es una puntuación que da el modelo a una detección; no es lo mismo que la precisión general del sistema. Si aumentamos el umbral, se aceptarán menos predicciones dudosas. Si lo disminuimos, el detector puede responder con mayor facilidad, pero también puede equivocarse más.

Buscamos que la aplicación funcione a **20 FPS o más**, pero ese valor debe comprobarse al ejecutar todo el sistema. No basta con medir únicamente MediaPipe o la cámara.

## 5. ¿Qué hay dentro de YOLO y cómo aprende?

YOLO es una red neuronal que procesa imágenes mediante capas matemáticas. No reconoce una nota porque tenga una regla escrita como «si levanta dos dedos, es RE». Aprende patrones visuales a partir de las fotografías y de las etiquetas que le proporcionamos.

Podemos entender su arquitectura en tres partes:

| Parte | Qué hace | Ejemplo en nuestro proyecto |
|---|---|---|
| **Backbone** | Extrae características visuales. | Aprende patrones relacionados con contornos, formas y disposición de la mano. |
| **Neck** | Combina características de diferentes tamaños. | Reúne información para detectar manos cercanas o alejadas. |
| **Head / Detect** | Realiza la predicción final. | Calcula la nota, su confianza y el recuadro de la mano. |

Dentro de esos bloques hay otras capas, entre ellas:

- **`Conv2d`:** aplica filtros numéricos a pequeñas regiones de la imagen o de otros mapas de características. Sus pesos pueden aprender.
- **`BatchNorm2d`:** normaliza las activaciones para ayudar al entrenamiento.
- **`SiLU`:** introduce una transformación no lineal; ayuda a representar relaciones más complejas.
- **`C3k2`:** agrupa varias operaciones y convoluciones para procesar características.
- **`SPPF`:** reúne información de regiones más amplias.
- **`C2PSA`:** relaciona características mediante mecanismos de atención.
- **`Upsample` y `Concat`:** cambian el tamaño o combinan mapas de características; no necesitan aprender pesos por sí mismas.

### ¿Qué es una convolución?

Una convolución usa una pequeña matriz de números, llamada **filtro** o *kernel*. El filtro recorre la información de entrada, multiplica sus valores por los de cada región y suma los resultados.

Un ejemplo simplificado sería:

```text
Fragmento de imagen       Filtro
1  2  1                  1   1   1
0  1  0                  0   0   0
0  0  0                 -1  -1  -1

Resultado = 1 + 2 + 1 = 4
```

El resultado representa cómo responde ese filtro a la región observada. Al repetirlo por toda la imagen, obtenemos un **mapa de características**.

En una red real intervienen muchos canales, filtros y operaciones. Las primeras capas pueden responder a bordes y contrastes; las posteriores combinan esa información para representar patrones más complejos. **No debemos decir que una capa específica reconoce un dedo concreto**, porque estas características se aprenden de forma distribuida.

### ¿Cómo se entrenan esas capas?

El proceso se repite a lo largo de muchas imágenes:

1. Una fotografía entra a YOLO y pasa por sus capas.
2. La red predice una nota y un recuadro.
3. Se comparan esas predicciones con la etiqueta correcta del dataset.
4. Las **funciones de pérdida** miden los errores de clasificación y localización.
5. Mediante **retropropagación**, se calculan los gradientes de los parámetros entrenables.
6. El **optimizador** modifica esos parámetros para intentar reducir el error.

Así aprenden los filtros convolucionales y otras capas de la red. Durante el reconocimiento en vivo se utilizan los pesos aprendidos, pero ya no se actualizan con cada imagen.

**Fine-tuning no es lo mismo que entrenar desde cero.** Nuestro procedimiento habitual carga `yolo26n.pt`, que ya trae pesos preentrenados, y los adapta. Si cargáramos solamente la arquitectura sin esos pesos, necesitaríamos entrenar desde cero. El proyecto está planteado para demostrar transferencia de aprendizaje.

## 6. ¿Cómo podemos ver las capas y las convoluciones reales?

Tenemos dos programas de análisis. Los dos **inspeccionan el modelo sin entrenarlo de nuevo ni modificar sus pesos**.

### `analizar_modelo.py` — Ver la arquitectura completa

Este programa recorre los bloques y subcapas, muestra sus nombres, tipos, parámetros entrenables y, cuando analiza una imagen, los tamaños de entrada y salida.

```powershell
py -3.14 analizar_modelo.py
```

Genera la carpeta `analisis_modelo`, con estos archivos:

- `capas.txt`: listado completo de capas y subcapas.
- `capas.csv`: tabla para revisar y comparar su información.
- `resumen.txt`: resumen de bloques, convoluciones, parámetros e historial de entrenamiento disponible.

### `ver_convoluciones.py` — Ver qué producen los filtros

Este programa recorre todas las capas `Conv2d` del modelo y pasa una fotografía por la red. Guarda una imagen por cada convolución ejecutada, con los pesos de un filtro y varios **mapas de características**.

```powershell
py -3.14 ver_convoluciones.py
```

Para elegir un modelo y una fotografía concretos:

```powershell
py -3.14 ver_convoluciones.py ".\resultados\notas\weights\best.pt" ".\manos\images\re_090.jpg"
```

Después abrimos este archivo en el navegador:

```text
convoluciones/convoluciones.html
```

La página permite revisar las convoluciones una por una. Por cada capa ejecutada veremos la fotografía original, una representación de los pesos de un filtro y **los primeros cuatro canales de salida**.

Estos mapas muestran respuestas internas, **no probabilidades de notas ni una explicación exacta de qué dedo reconoce cada filtro**. Sus colores se ajustan para poder ver los patrones. El programa también identifica las convoluciones que existen en la arquitectura, pero no se ejecutaron en esa pasada.

Para comprobar que hubo aprendizaje no basta con mostrar las capas: también debemos presentar `results.csv`, los pesos entrenados y los resultados de validación y prueba.

## 7. Orden recomendado para trabajar

Si comenzamos desde la captura, este es el recorrido:

```text
0. instalador_dependencias.py  Instalar las bibliotecas (una vez)
1. capturar_manos.py       Tomar fotografías y guardar etiquetas
2. contar_manos.py         Comprobar cantidades y archivos
3. revisar_manos.py        Revisar visualmente las anotaciones
4. preparar_manos.py       Incorporar los datos nuevos a YOLO
5. entrenar_modelo.py      Entrenar o actualizar el modelo
6. evaluar_modelo.py       Revisar los resultados de validación
7. reconocer_notas.py      Probar las notas con la cámara y el sonido
8. analizar_modelo.py      Examinar las capas y el entrenamiento
9. ver_convoluciones.py    Observar las convoluciones del modelo
10. evaluar_modelo.py --test  Hacer la evaluación final independiente
```

**Si `datos_yolo` ya está preparado y no agregamos fotografías, podemos pasar directamente al entrenamiento o al reconocimiento**, según la etapa en la que estemos. No necesitamos ejecutar todos los archivos cada vez.

Cuando tomemos fotos nuevas para entrenar, primero las revisamos, después ejecutamos `preparar_manos.py` y finalmente actualizamos el modelo. Si solo queremos usar un `best.pt` que ya tenemos, basta con abrir `reconocer_notas.py`.

## 8. Qué debemos demostrar al presentar el proyecto

Nuestro trabajo no consiste solamente en mostrar que la cámara reconoce una mano. Debemos explicar **qué datos reunimos, qué aprendió YOLO y cómo comprobamos su funcionamiento**.

Para ello conservamos el dataset original, las etiquetas, la configuración del entrenamiento, los pesos, las gráficas y las métricas. También necesitamos ejemplos de detecciones correctas e incorrectas, una prueba independiente por nota y las pruebas funcionales de la aplicación.

El reconocimiento de gestos se plantea como adaptación del proyecto original de detección de objetos. **El seguimiento de una mano y los recuadros en pantalla no equivalen por sí solos a un anclaje espacial de realidad aumentada**; cualquier sustitución de ese requisito debe documentarse como una adaptación autorizada.

La meta final es que el sistema reconozca de manera consistente los siete gestos, reproduzca la nota correspondiente, funcione localmente y podamos explicar con claridad **cómo se entrenó y qué ocurre dentro de la red neuronal**.
