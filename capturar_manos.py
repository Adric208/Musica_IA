import cv2
import sys
import time
import mediapipe as mp
from pathlib import Path
from elegir_camara import elegir_camara
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
carpeta = Path(__file__).parent
manos = carpeta / "manos"
pruebas_nuevas = carpeta / "pruebas_nuevas"
modo_test = "--test" in sys.argv
destino = pruebas_nuevas if modo_test else manos
fotos = destino / "images"
etiquetas = destino / "labels"
modelo = carpeta / "hand_landmarker.task"
fotos.mkdir(parents=True, exist_ok=True)
etiquetas.mkdir(parents=True, exist_ok=True)
directorios_nombres = [
    manos / "images",
    manos / "labels",
    pruebas_nuevas / "images",
    pruebas_nuevas / "labels",
]
for grupo in ["train", "val", "test"]:
    directorios_nombres.extend([
        carpeta / "datos_yolo" / grupo / "images",
        carpeta / "datos_yolo" / grupo / "labels",
    ])
nombres_usados = {
    archivo.stem.casefold()
    for directorio in directorios_nombres if directorio.is_dir()
    for archivo in directorio.iterdir() if archivo.is_file()
}
if not modelo.exists():
    print("Falta hand_landmarker.task en la carpeta Programa")
    raise SystemExit
uniones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
def guardar(foto, nota, numero=None, cuadro=None):
    cantidad = 1
    while True:
        nombre_archivo = f"{nota}_{persona}_{cantidad:03d}"
        if nombre_archivo.casefold() not in nombres_usados:
            break
        cantidad += 1
    alto, ancho = foto.shape[:2]
    texto = ""
    if cuadro is not None:
        x, y, w, h = cuadro
        cx = (x + w / 2) / ancho
        cy = (y + h / 2) / alto
        texto = f"{numero} {cx:.6f} {cy:.6f} {w/ancho:.6f} {h/alto:.6f}\n"
    archivo_foto = fotos / f"{nombre_archivo}.jpg"
    archivo_etiqueta = etiquetas / f"{nombre_archivo}.txt"
    if not cv2.imwrite(str(archivo_foto), foto):
        print("No se pudo guardar la foto")
        return
    try:
        archivo_etiqueta.write_text(texto, encoding="utf-8")
        nombres_usados.add(nombre_archivo.casefold())
        print("Guardada:", nombre_archivo)
    except OSError as error:
        archivo_foto.unlink(missing_ok=True)
        print("No se pudo guardar la etiqueta:", error)
camara, nombre, persona = elegir_camara()
if camara is None:
    print("No se selecciono ninguna camara o participante")
    raise SystemExit
print("Usando:", nombre)
print("Tomando fotos:", persona.capitalize())
print("Destino:", fotos)
if modo_test:
    print("MODO TEST: usa una sesion nueva e independiente.")
print("1=DO 2=RE 3=MI 4=FA 5=SOL 6=LA 7=SI")
print("0=Fondo sin mano | ESC=Salir")
opciones = mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(modelo)), running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6, min_tracking_confidence=0.6)
anterior = time.perf_counter()
marca_anterior = 0
fps = 0.0
try:
    with mp.tasks.vision.HandLandmarker.create_from_options(opciones) as detector:
        while True:
            bien, foto = camara.read()
            if not bien:
                print("No se recibe video")
                break
            foto = cv2.flip(foto, 1)
            alto, ancho = foto.shape[:2]
            imagen = cv2.cvtColor(foto, cv2.COLOR_BGR2RGB)
            imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=imagen)
            marca = max(int(time.monotonic() * 1000), marca_anterior + 1)
            marca_anterior = marca
            resultado = detector.detect_for_video(imagen_mp, marca)
            pantalla = foto.copy()
            cuadro = None
            if resultado.hand_landmarks:
                mano = resultado.hand_landmarks[0]
                puntos = [(max(0, min(ancho - 1, int(p.x * ancho))), max(0, min(alto - 1, int(p.y * alto)))) for p in mano]
                for a, b in uniones:
                    cv2.line(pantalla, puntos[a], puntos[b], (50, 220, 255), 2)
                for punto in puntos:
                    cv2.circle(pantalla, punto, 4, (0, 200, 50), -1)
                x1 = max(0, min(p[0] for p in puntos) - 22)
                y1 = max(0, min(p[1] for p in puntos) - 22)
                x2 = min(ancho, max(p[0] for p in puntos) + 23)
                y2 = min(alto, max(p[1] for p in puntos) + 23)
                cuadro = (x1, y1, x2 - x1, y2 - y1)
                cv2.rectangle(pantalla, (x1, y1), (x2, y2), (0, 240, 0), 2)
                cv2.putText(pantalla, "MANO DETECTADA", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            else:
                cv2.putText(pantalla, "MUESTRA TU MANO", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)
            ahora = time.perf_counter()
            cambio = ahora - anterior
            anterior = ahora
            if cambio > 0:
                fps = fps * 0.85 + (1 / cambio) * 0.15 if fps else 1 / cambio
            cv2.rectangle(pantalla, (0, 0), (ancho, 90), (25, 25, 25), -1)
            cv2.putText(pantalla, f"Capturando: {persona.capitalize()}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(pantalla, "1-7: NOTAS | 0: FONDO | ESC: SALIR", (10, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(pantalla, f"FPS: {fps:.1f}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("Capturar manos", pantalla)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == 27:
                break
            if ord("1") <= tecla <= ord("7"):
                if cuadro is None:
                    print("Primero muestra la mano frente a la camara")
                    continue
                numero = tecla - ord("1")
                guardar(foto, notas[numero], numero, cuadro)
            elif tecla == ord("0"):
                if cuadro is None:
                    guardar(foto, "fondo")
                else:
                    print("Retira la mano antes de guardar el fondo")
finally:
    camara.release()
    cv2.destroyAllWindows()
print("Captura hecha")
