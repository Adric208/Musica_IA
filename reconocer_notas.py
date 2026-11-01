import cv2
import math
import struct
import time
import wave
from collections import deque
from pathlib import Path
import torch
from ultralytics import YOLO
from elegir_camara import elegir_camara
try:
    import winsound
except ImportError:
    winsound = None
notas = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]
frecuencias = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88]
carpeta = Path(__file__).resolve().parent
sonidos = carpeta / "sonidos"
def preparar_sonidos():
    if winsound is None:
        print("Los sonidos requieren Windows; el reconocimiento funcionara sin ellos.")
        return
    sonidos.mkdir(exist_ok=True)
    for nota, frecuencia in zip(notas, frecuencias):
        archivo = sonidos / f"{nota.lower()}.wav"
        if archivo.exists():
            continue
        muestras = 22050
        duracion = 0.3
        with wave.open(str(archivo), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(muestras)
            for n in range(int(muestras * duracion)):
                segundo = n / muestras
                entrada = min(1.0, segundo / 0.015)
                salida = min(1.0, (duracion - segundo) / 0.055)
                volumen = max(0.0, min(entrada, salida))
                onda = math.sin(2 * math.pi * frecuencia * segundo)
                valor = int(32767 * 0.32 * volumen * onda)
                audio.writeframesraw(struct.pack("<h", valor))
def reproducir(numero):
    if winsound is None:
        return
    if numero < 0:
        winsound.PlaySound(None, 0)
        return
    ruta = sonidos / f"{notas[numero].lower()}.wav"
    winsound.PlaySound(str(ruta), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
def elegir_pesos():
    archivos = list((carpeta / "resultados").glob("notas*/weights/best.pt"))
    if not archivos:
        return None
    return max(archivos, key=lambda archivo: archivo.stat().st_mtime)
def iniciar():
    pesos = elegir_pesos()
    if pesos is None:
        print("Todavia no existe best.pt. Ejecuta entrenar_modelo.py primero.")
        return
    print("Modelo:", pesos)
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print("Dispositivo:", torch.cuda.get_device_name(0) if dispositivo == 0 else "CPU")
    modelo = YOLO(str(pesos))
    camara, nombre, persona = elegir_camara()
    if camara is None:
        print("No se selecciono camara.")
        return
    print("Camara:", nombre)
    print("El integrante elegido no modifica las predicciones.")
    print("M=activar o silenciar sonido | + y -=confianza | ESC=salir")
    preparar_sonidos()
    historial = deque(maxlen=5)
    nota_actual = -1
    umbral = 0.55
    sonido_activo = True
    anterior = time.perf_counter()
    fps = 0.0
    try:
        while True:
            bien, foto = camara.read()
            if not bien:
                print("La camara dejo de enviar imagen.")
                break
            foto = cv2.flip(foto, 1)
            inicio = time.perf_counter()
            resultado = modelo.predict(source=foto, imgsz=512, conf=umbral, device=dispositivo, max_det=3, verbose=False)[0]
            tiempo_modelo = (time.perf_counter() - inicio) * 1000
            pantalla = foto.copy()
            seleccionada = -1
            mejor = -1.0
            if resultado.boxes is not None:
                for caja in resultado.boxes:
                    clase = int(caja.cls.item())
                    confianza = float(caja.conf.item())
                    if not 0 <= clase < len(notas):
                        continue
                    x1, y1, x2, y2 = [int(valor) for valor in caja.xyxy[0].tolist()]
                    cv2.rectangle(pantalla, (x1, y1), (x2, y2), (0, 230, 80), 2)
                    cv2.putText(pantalla, f"{notas[clase]} {confianza:.2f}", (x1, max(20, y1 - 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 80), 2)
                    if confianza > mejor:
                        seleccionada = clase
                        mejor = confianza
            historial.append(seleccionada)
            if len(historial) == 5:
                candidata = max(set(historial), key=historial.count)
                if historial.count(candidata) >= 4 and candidata != nota_actual:
                    nota_actual = candidata
                    if sonido_activo:
                        reproducir(nota_actual)
                    print("Nota:", notas[nota_actual] if nota_actual >= 0 else "SIN MANO")
            ahora = time.perf_counter()
            cambio = ahora - anterior
            anterior = ahora
            if cambio > 0:
                fps = fps * 0.85 + (1 / cambio) * 0.15 if fps else 1 / cambio
            alto, ancho = pantalla.shape[:2]
            cv2.rectangle(pantalla, (0, 0), (ancho, 116), (25, 25, 25), -1)
            texto = notas[nota_actual] if nota_actual >= 0 else "SIN NOTA"
            cv2.putText(pantalla, "NOTA: " + texto, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
            cv2.putText(pantalla, f"FPS: {fps:.1f} | YOLO: {tiempo_modelo:.0f} ms | Conf: {umbral:.2f}", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.59, (0, 240, 100), 2)
            cv2.putText(pantalla, "M: sonido " + ("ON" if sonido_activo else "OFF") + " | +/-: confianza | ESC: salir", (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1)
            if fps and fps < 20:
                cv2.putText(pantalla, "FPS POR DEBAJO DE 20", (12, alto - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
            cv2.imshow("IA Musical - Reconocimiento automatico", pantalla)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == 27:
                break
            if tecla == ord("m"):
                sonido_activo = not sonido_activo
                if not sonido_activo:
                    reproducir(-1)
            if tecla in [ord("+"), ord("=")]:
                umbral = min(0.95, round(umbral + 0.05, 2))
            if tecla in [ord("-"), ord("_")]:
                umbral = max(0.10, round(umbral - 0.05, 2))
    finally:
        reproducir(-1)
        camara.release()
        cv2.destroyAllWindows()
    print("Reconocimiento terminado")
if __name__ == "__main__":
    iniciar()
