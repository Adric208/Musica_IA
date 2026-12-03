from pathlib import Path
import csv
import sys
import cv2
import torch
from ultralytics import YOLO
carpeta = Path(__file__).resolve().parent
salida = carpeta / "analisis_modelo"
salida.mkdir(exist_ok=True)
# busca el modelo entrenado mas reciente
modelos = sorted((carpeta / "resultados").glob("**/weights/best.pt"), key=lambda x: x.stat().st_mtime)
if len(sys.argv) > 1:
    archivo = Path(sys.argv[1])
    if not archivo.is_absolute():
        archivo = carpeta / archivo
elif modelos:
    archivo = modelos[-1]
else:
    archivo = carpeta / "yolo26n.pt"
if not archivo.is_file():
    print("No encontre un modelo. Indica la ruta de best.pt como primer argumento.")
    raise SystemExit
modelo = YOLO(str(archivo))
red = modelo.model
bloques = list(red.model)
limite = len(red.yaml.get("backbone", []))
pesos = sum(p.numel() for p in red.parameters())
entrenables = sum(p.numel() for p in red.parameters() if p.requires_grad)
convoluciones = sum(isinstance(capa, torch.nn.Conv2d) for capa in red.modules())
print("Modelo:", archivo)
print("Clases:", modelo.names)
print("Bloques principales:", len(bloques))
print("Convoluciones:", convoluciones)
print("Parametros:", pesos)
print("Parametros entrenables:", entrenables)
print("\nBloques principales")
for numero, bloque in enumerate(bloques):
    if numero < limite:
        parte = "backbone"
    elif numero == len(bloques) - 1:
        parte = "deteccion"
    else:
        parte = "neck"
    cantidad = sum(p.numel() for p in bloque.parameters())
    print(f"{numero:2}  {parte:10} {type(bloque).__name__:15} {cantidad} parametros")
# obtiene los tamanos de los datos que pasan por cada capa
def formas(valor):
    if isinstance(valor, torch.Tensor):
        return [str(tuple(valor.shape))]
    if isinstance(valor, (tuple, list)):
        resultado = []
        for parte in valor:
            resultado.extend(formas(parte))
        return resultado
    if isinstance(valor, dict):
        resultado = []
        for parte in valor.values():
            resultado.extend(formas(parte))
        return resultado
    return []
pasos = {}
def observar(nombre):
    def guardar(capa, entrada, resultado):
        pasos[nombre] = (" / ".join(formas(entrada)), " / ".join(formas(resultado)))
    return guardar
fotos = sorted((carpeta / "manos" / "images").glob("*.jpg"))
if len(sys.argv) > 2:
    foto = Path(sys.argv[2])
    if not foto.is_absolute():
        foto = carpeta / foto
elif fotos:
    foto = fotos[0]
else:
    foto = None
if foto is not None:
    imagen = cv2.imread(str(foto))
    if imagen is None:
        print("No pude abrir la fotografia:", foto)
    else:
        print("\nRevisando el paso de una imagen por todas las capas:", foto.name)
        imagen = cv2.resize(imagen, (512, 512))
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(imagen).permute(2, 0, 1).unsqueeze(0).float() / 255
        red.cpu().eval()
        ganchos = []
        for nombre, capa in red.named_modules():
            if nombre:
                ganchos.append(capa.register_forward_hook(observar(nombre)))
        try:
            with torch.no_grad():
                red(tensor)
        finally:
            for gancho in ganchos:
                gancho.remove()
else:
    print("\nNo hay fotografias para probar el paso por las capas.")
# guarda todas las capas, incluso las que estan dentro de otros bloques
filas = []
lineas = []
for nombre, capa in red.named_modules():
    if not nombre:
        continue
    partes = nombre.split(".")
    numero = int(partes[1]) if len(partes) > 1 and partes[0] == "model" and partes[1].isdigit() else -1
    if numero < 0:
        seccion = "general"
    elif numero < limite:
        seccion = "backbone"
    elif numero == len(bloques) - 1:
        seccion = "deteccion"
    else:
        seccion = "neck"
    tipo = type(capa).__name__
    cantidad = sum(p.numel() for p in capa.parameters(recurse=False))
    aprende = sum(p.numel() for p in capa.parameters(recurse=False) if p.requires_grad)
    detalle = ""
    if isinstance(capa, torch.nn.Conv2d):
        detalle = f"filtro={capa.kernel_size}, paso={capa.stride}, canales={capa.in_channels}->{capa.out_channels}"
    elif isinstance(capa, torch.nn.BatchNorm2d):
        detalle = f"canales={capa.num_features}"
    elif isinstance(capa, torch.nn.MaxPool2d):
        detalle = f"filtro={capa.kernel_size}"
    entrada, resultado = pasos.get(nombre, ("", ""))
    filas.append([nombre, seccion, tipo, cantidad, aprende, detalle, entrada, resultado])
    nivel = "  " * max(0, len(partes) - 2)
    lineas.append(f"{nivel}{nombre} | {tipo} | parametros: {cantidad} | entrada: {entrada or '-'} | salida: {resultado or '-'} {detalle}")
with (salida / "capas.csv").open("w", encoding="utf-8-sig", newline="") as archivo_csv:
    escritor = csv.writer(archivo_csv)
    escritor.writerow(["nombre", "parte", "tipo", "parametros", "entrenables", "detalle", "entrada", "salida"])
    escritor.writerows(filas)
(salida / "capas.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
resumen = [f"modelo: {archivo}", f"clases: {modelo.names}", f"bloques principales: {len(bloques)}", f"modulos y subcapas: {len(filas)}", f"convoluciones: {convoluciones}", f"parametros totales: {pesos}", f"parametros entrenables: {entrenables}", f"capas ejecutadas con una imagen: {len(pasos)}"]
# revisa las epocas registradas, si el entrenamiento dejo un historial
registro = archivo.parent.parent / "results.csv" if archivo.parent.name == "weights" else None
if registro is not None and registro.exists():
    with registro.open("r", encoding="utf-8-sig", newline="") as archivo_csv:
        historial = [{clave.strip(): valor for clave, valor in fila.items() if clave} for fila in csv.DictReader(archivo_csv)]
    resumen.append(f"historial de entrenamiento: {registro}")
    resumen.append(f"epocas registradas: {len(historial)}")
    if historial:
        columnas = ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
        for columna in columnas:
            try:
                inicio = float(historial[0][columna])
                final = float(historial[-1][columna])
                resumen.append(f"{columna}: primera epoca {inicio:.4f}, ultima epoca {final:.4f}")
            except (KeyError, ValueError, TypeError):
                continue
else:
    resumen.append("no se encontro results.csv: no es posible revisar la evolucion del entrenamiento")
resumen.append("los parametros entrenables indican que pueden aprender, no prueban por si solos que ya se entrenaron")
(salida / "resumen.txt").write_text("\n".join(resumen) + "\n", encoding="utf-8")
print("\nModulos revisados:", len(filas))
print("Capas ejecutadas en la prueba:", len(pasos))
print("Archivos creados: analisis_modelo/capas.txt, capas.csv y resumen.txt")
print("Este programa solo analiza. No entrena ni cambia las fotografias o los pesos.")
