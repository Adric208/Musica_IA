from pathlib import Path
import sys
import csv
import cv2
import numpy as np
import torch
from ultralytics import YOLO
# trabaja con los archivos del proyecto
carpeta = Path(__file__).resolve().parent
salida = carpeta / "convoluciones"
salida.mkdir(exist_ok=True)
modelos = sorted((carpeta / "resultados").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
if len(sys.argv) > 1:
    archivo = Path(sys.argv[1])
    if not archivo.is_absolute():
        archivo = carpeta / archivo
elif modelos:
    archivo = modelos[-1]
else:
    print("No encontre best.pt. Entrena el modelo o indica su ruta.")
    raise SystemExit
if not archivo.is_file():
    print("No existe el modelo:", archivo)
    raise SystemExit
if len(sys.argv) > 2:
    foto = Path(sys.argv[2])
    if not foto.is_absolute():
        foto = carpeta / foto
else:
    imagenes = sorted((carpeta / "manos" / "images").glob("*.jpg"))
    foto = imagenes[0] if imagenes else None
if foto is None or not foto.is_file():
    print("No encontre una fotografia. Indica su ruta como segundo argumento.")
    raise SystemExit
imagen = cv2.imread(str(foto))
if imagen is None:
    print("No pude abrir la fotografia:", foto)
    raise SystemExit
# carga el modelo que ya se entreno
modelo = YOLO(str(archivo))
red = modelo.model.cpu().eval()
limite = len(red.yaml.get("backbone", []))
conv = [(nombre, capa) for nombre, capa in red.named_modules() if isinstance(capa, torch.nn.Conv2d)]
print("Modelo:", archivo.name)
print("Imagen:", foto.name)
print("Convoluciones encontradas:", len(conv))
foto_pequena = cv2.resize(imagen, (240, 240))
cv2.imwrite(str(salida / "foto_original.jpg"), imagen)
# convierte valores numericos en colores para poder verlos
def colores(valores):
    valores = np.nan_to_num(valores, nan=0.0, posinf=0.0, neginf=0.0)
    minimo = float(valores.min())
    maximo = float(valores.max())
    if maximo > minimo:
        valores = (valores - minimo) * 255 / (maximo - minimo)
    else:
        valores = np.zeros_like(valores)
    valores = cv2.resize(valores.astype(np.uint8), (240, 240))
    return cv2.applyColorMap(valores, cv2.COLORMAP_VIRIDIS)
def cuadro(imagen, texto):
    fondo = np.zeros((275, 250, 3), dtype=np.uint8)
    fondo[28:268, 5:245] = imagen
    cv2.putText(fondo, texto, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return fondo
# toma los resultados de todas las convoluciones
vistos = {}
def guardar(nombre, numero, capa):
    def revisar(modulo, entrada, resultado):
        if nombre in vistos or not isinstance(resultado, torch.Tensor) or resultado.ndim != 4:
            return
        datos = resultado[0].detach().float().cpu().numpy()
        filtro = capa.weight[0, 0].detach().float().cpu().numpy()
        paneles = [cuadro(foto_pequena, "foto original"), cuadro(colores(filtro), "pesos del filtro 0")]
        for canal in range(4):
            if canal < datos.shape[0]:
                paneles.append(cuadro(colores(datos[canal]), f"salida canal {canal}"))
            else:
                paneles.append(cuadro(np.zeros((240, 240, 3), np.uint8), "sin canal"))
        primera = np.hstack(paneles[:3])
        segunda = np.hstack(paneles[3:])
        panel = np.vstack([primera, segunda])
        nombre_foto = f"conv_{numero:03d}.jpg"
        cv2.imwrite(str(salida / nombre_foto), panel)
        vistos[nombre] = (tuple(entrada[0].shape), tuple(resultado.shape), nombre_foto)
    return revisar
ganchos = []
for numero, (nombre, capa) in enumerate(conv, 1):
    ganchos.append(capa.register_forward_hook(guardar(nombre, numero, capa)))
imagen_rgb = cv2.cvtColor(cv2.resize(imagen, (512, 512)), cv2.COLOR_BGR2RGB)
tensor = torch.from_numpy(imagen_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
try:
    with torch.no_grad():
        red(tensor)
finally:
    for gancho in ganchos:
        gancho.remove()
# prepara el informe para abrirlo en el navegador
filas = []
pagina = ['<!doctype html><html lang="es"><meta charset="utf-8"><title>Convoluciones de YOLO</title>']
pagina.append('<style>body{font-family:Arial,sans-serif;max-width:1000px;margin:35px auto;padding:0 18px;line-height:1.5;background:#f8fafc;color:#172033}section{background:white;padding:18px;margin:18px 0;border:1px solid #d7dce4;border-radius:12px}img{max-width:100%;height:auto}small{color:#526076}</style>')
pagina.append(f'<h1>Convoluciones del modelo</h1><p>Modelo: {archivo.name} | Foto: {foto.name}</p>')
pagina.append('<p>Las imagenes muestran los valores de los filtros y las respuestas internas a la foto. Los colores se normalizan por separado para poder observar las formas: <b>no son probabilidades ni muestran directamente la nota reconocida</b>.</p>')
for numero, (nombre, capa) in enumerate(conv, 1):
    bloque = nombre.split(".")
    indice = int(bloque[1]) if len(bloque) > 1 and bloque[0] == "model" and bloque[1].isdigit() else -1
    parte = "backbone" if 0 <= indice < limite else "deteccion" if indice == len(red.model) - 1 else "neck"
    pesos = capa.weight.numel() + (capa.bias.numel() if capa.bias is not None else 0)
    entrenables = sum(p.numel() for p in capa.parameters() if p.requires_grad)
    entrada, resultado, nombre_foto = vistos.get(nombre, ("sin ejecutar", "sin ejecutar", ""))
    filas.append([numero, nombre, parte, capa.kernel_size, capa.stride, capa.in_channels, capa.out_channels, pesos, entrenables, entrada, resultado, nombre_foto])
    pagina.append(f'<section><h3>{numero}. {nombre} ({parte})</h3>')
    pagina.append(f'<p>Filtro: {capa.kernel_size} | Paso: {capa.stride} | Canales: {capa.in_channels} a {capa.out_channels} | Pesos: {pesos:,}</p>')
    pagina.append(f'<small>Entrada: {entrada} | Salida: {resultado}</small>')
    if nombre_foto:
        pagina.append(f'<p><img src="{nombre_foto}" alt="Mapas de activacion de {nombre}"></p>')
    else:
        pagina.append('<p>Esta convolucion existe, pero no se ejecuto en esta pasada del modelo.</p>')
    pagina.append('</section>')
pagina.append('</html>')
(salida / "convoluciones.html").write_text("\n".join(pagina), encoding="utf-8")
with (salida / "capas.csv").open("w", encoding="utf-8-sig", newline="") as archivo_csv:
    escritor = csv.writer(archivo_csv)
    escritor.writerow(["numero", "nombre", "parte", "filtro", "paso", "canales_entrada", "canales_salida", "pesos", "entrenables", "forma_entrada", "forma_salida", "imagen"])
    escritor.writerows(filas)
lineas = ["modelo: " + str(archivo), "fotografia: " + str(foto), f"convoluciones registradas: {len(conv)}", f"convoluciones ejecutadas: {len(vistos)}", "", "Todas las capas y subcapas del modelo:"]
for nombre, capa in red.named_modules():
    if nombre:
        lineas.append(f"{nombre} | {type(capa).__name__} | parametros propios: {sum(p.numel() for p in capa.parameters(recurse=False))}")
# revisa los resultados de entrenamiento si existen
registro = archivo.parent.parent / "results.csv" if archivo.parent.name == "weights" else None
if registro is not None and registro.is_file():
    with registro.open(encoding="utf-8-sig", newline="") as archivo_csv:
        historial = list(csv.DictReader(archivo_csv))
    lineas.append("")
    lineas.append(f"registro de entrenamiento: {registro}")
    lineas.append(f"epocas registradas: {len(historial)}")
    if historial:
        inicio = {clave.strip(): valor for clave, valor in historial[0].items() if clave}
        final = {clave.strip(): valor for clave, valor in historial[-1].items() if clave}
        for clave in ["train/box_loss", "train/cls_loss", "metrics/mAP50(B)", "metrics/precision(B)", "metrics/recall(B)"]:
            if clave in inicio and clave in final:
                lineas.append(f"{clave}: inicio {inicio[clave]} | final {final[clave]}")
else:
    lineas.append("No se encontro results.csv; este programa no puede confirmar la evolucion del entrenamiento.")
(salida / "capas.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("Convoluciones con imagen:", len(vistos))
print("Abre: convoluciones/convoluciones.html")
print("Tambien se crearon capas.csv y capas.txt")
print("El analizador no entrena ni modifica best.pt.")
