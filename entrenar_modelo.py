from pathlib import Path
import torch
from ultralytics import YOLO
carpeta = Path(__file__).resolve().parent
archivo = carpeta / "datos_yolo" / "datos.yaml"
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
def contar(grupo, numero):
    cantidad = 0
    for etiqueta in (carpeta / "datos_yolo" / grupo / "labels").glob("*.txt"):
        for linea in etiqueta.read_text(encoding="utf-8").splitlines():
            if linea.split() and linea.split()[0] == str(numero):
                cantidad += 1
    return cantidad
def entrenar():
    if not archivo.is_file():
        print("Primero ejecuta preparar_manos.py")
        return
    faltan = []
    for numero, nota in enumerate(notas):
        if contar("train", numero) == 0 or contar("val", numero) == 0:
            faltan.append(nota.upper())
    if faltan:
        print("No se puede entrenar: faltan fotos de entrenamiento o validacion de", ", ".join(faltan))
        return
    if not torch.cuda.is_available():
        print("La GPU NVIDIA no esta disponible en PyTorch. Revisa tu instalacion CUDA.")
        return
    print("Entrenando con:", torch.cuda.get_device_name(0))
    print("La validacion es provisional hasta contar con sesiones independientes.")
    modelo = YOLO("yolo26n.pt")
    modelo.train(data=str(archivo), epochs=50, imgsz=512, batch=16, device=0, workers=0, patience=12, seed=42, project=str(carpeta / "resultados"), name="notas", plots=True)
    print("Modelo entrenado. Revisa resultados/notas/weights/best.pt")
if __name__ == "__main__":
    entrenar()
