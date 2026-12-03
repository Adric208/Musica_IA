import hashlib
import json
import os
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
carpeta = Path(__file__).resolve().parent
datos = carpeta / "datos_yolo"
archivo = datos / "datos.yaml"
registro = datos / "registro.json"
resultados = carpeta / "resultados"
estado_archivo = resultados / "estado_entrenamiento.json"
def version_datos():
    informacion = json.loads(registro.read_text(encoding="utf-8"))
    archivos = informacion["archivos"]
    utiles = []
    for nombre, dato in sorted(archivos.items()):
        if dato["grupo"] in ["train", "val"]:
            utiles.append([nombre, dato["grupo"], dato["huella"], dato["etiqueta"]])
    texto = json.dumps(utiles, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()
def contar(grupo, numero):
    etiquetas = datos / grupo / "labels"
    if not etiquetas.is_dir():
        return 0
    cantidad = 0
    for archivo_txt in etiquetas.glob("*.txt"):
        for linea in archivo_txt.read_text(encoding="utf-8").splitlines():
            partes = linea.split()
            if partes and partes[0] == str(numero):
                cantidad += 1
    return cantidad
def entrenar():
    if not archivo.is_file() or not registro.is_file():
        print("Primero ejecuta preparar_manos.py actualizado para crear datos.yaml y registro.json")
        return
    try:
        version = version_datos()
    except (OSError, ValueError, KeyError) as error:
        print("No se pudo revisar el registro del dataset:", error)
        return
    estado = {}
    if estado_archivo.is_file():
        try:
            estado = json.loads(estado_archivo.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("No se pudo leer el historial anterior; se realizara un nuevo entrenamiento.")
    pesos_anterior = carpeta / estado.get("pesos", "no_existe.pt")
    reiniciar = "--desde-cero" in sys.argv
    forzar = "--forzar" in sys.argv or reiniciar
    if version == estado.get("version") and pesos_anterior.is_file() and not forzar:
        print("El dataset de entrenamiento no ha cambiado. No hay que volver a entrenar.")
        print("Modelo disponible:", pesos_anterior)
        print("Usa --forzar para entrenar otra vez o --desde-cero para empezar de nuevo.")
        return
    faltan = []
    print("=== REVISION ANTES DE ENTRENAR ===")
    for numero, nota in enumerate(notas):
        cantidad_train = contar("train", numero)
        cantidad_val = contar("val", numero)
        print(f"{nota.upper()}: train={cantidad_train}, val={cantidad_val}")
        if cantidad_train == 0 or cantidad_val == 0:
            faltan.append(nota)
    if faltan:
        print("Faltan imagenes de entrenamiento o validacion para:", ", ".join(faltan))
        return
    if not torch.cuda.is_available():
        print("No se detecto CUDA. Revisa la instalacion de PyTorch para tu tarjeta NVIDIA.")
        return
    print("GPU:", torch.cuda.get_device_name(0))
    if pesos_anterior.is_file() and not reiniciar:
        origen = str(pesos_anterior)
        epocas = 20
        print("Hay fotos nuevas o cambios: continuaremos desde el ultimo best.pt")
    else:
        origen = "yolo26n.pt"
        epocas = 50
        print("Entrenaremos desde los pesos preentrenados de YOLO")
    print("Modelo inicial:", origen)
    print("Epocas maximas:", epocas, "| Imagen: 512 | Lote: 16")
    print("Se entrenara con train; val es para validar. test queda reservado.")
    modelo = YOLO(origen)
    try:
        modelo.train(data=str(archivo), epochs=epocas, imgsz=512, batch=16, device=0, workers=0, patience=12, seed=42, project=str(resultados), name="notas", plots=True, cache="ram")
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            print("No alcanzo la memoria. Reduce batch=16 a batch=8 o cambia cache='ram' a cache=False.")
        raise
    salida = Path(modelo.trainer.save_dir)
    mejor = salida / "weights" / "best.pt"
    if not mejor.is_file():
        print("El entrenamiento termino sin generar best.pt. Revisa los mensajes anteriores.")
        return
    resultados.mkdir(exist_ok=True)
    nuevo_estado = {"version": version, "pesos": mejor.relative_to(carpeta).as_posix(), "origen": origen, "epocas_maximas": epocas}
    temporal = resultados / "estado_entrenamiento.json.tmp"
    temporal.write_text(json.dumps(nuevo_estado, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporal, estado_archivo)
    print("=== ENTRENAMIENTO TERMINADO ===")
    print("Modelo:", mejor)
    print("Graficas y metricas:", salida / "results.csv")
    print("Historial actualizado:", estado_archivo)
if __name__ == "__main__":
    entrenar()
