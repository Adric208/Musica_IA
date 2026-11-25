from pathlib import Path
import sys
import torch
from ultralytics import YOLO
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
carpeta = Path(__file__).resolve().parent
archivo = carpeta / "datos_yolo" / "datos.yaml"
def buscar_modelo():
    modelos = list((carpeta / "resultados").glob("notas*/weights/best.pt"))
    return max(modelos, key=lambda ruta: ruta.stat().st_mtime) if modelos else None
def contar_prueba(numero):
    etiquetas = carpeta / "datos_yolo" / "test" / "labels"
    cantidad = 0
    for archivo_txt in etiquetas.glob("*.txt"):
        for linea in archivo_txt.read_text(encoding="utf-8").splitlines():
            partes = linea.split()
            if partes and partes[0] == str(numero):
                cantidad += 1
    return cantidad
def evaluar():
    pruebas = "--test" in sys.argv
    grupo = "test" if pruebas else "val"
    pesos = buscar_modelo()
    if pesos is None or not archivo.is_file():
        print("Faltan el modelo best.pt o el archivo datos_yolo/datos.yaml")
        return
    if pruebas:
        faltan = [nota.upper() for numero, nota in enumerate(notas) if contar_prueba(numero) < 10]
        if faltan:
            print("No se evaluara el conjunto TEST porque faltan 10 imagenes por nota de:", ", ".join(faltan))
            print("Captura las pruebas en una sesion distinta y colocalas en datos_yolo/test.")
            return
        print("TEST: usalo solo cuando el modelo y sus ajustes ya esten definidos.")
        print("El programa verifica la cantidad, no puede confirmar por si solo que las sesiones sean independientes.")
    print("Evaluando:", grupo)
    print("Modelo:", pesos)
    modelo = YOLO(str(pesos))
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    medidas = modelo.val(data=str(archivo), split=grupo, imgsz=512, batch=16, device=dispositivo, workers=0, plots=True, project=str(carpeta / "resultados"), name="evaluacion_" + grupo, verbose=True)
    print("=== RESULTADOS ", grupo.upper(), " ===")
    print(f"Precision: {medidas.box.mp:.4f}")
    print(f"Recall: {medidas.box.mr:.4f}")
    print(f"mAP@0.5: {medidas.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {medidas.box.map:.4f}")
    print("Nota    Precision  Recall  AP50  AP50-95")
    for posicion, clase in enumerate(medidas.box.ap_class_index):
        p, r, ap50, ap = medidas.box.class_result(posicion)
        print(f"{notas[int(clase)].upper():<7} {p:.3f}     {r:.3f}   {ap50:.3f}  {ap:.3f}")
    print("Graficas:", medidas.save_dir)
if __name__ == "__main__":
    evaluar()
