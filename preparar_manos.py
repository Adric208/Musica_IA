import math
import re
import shutil
import hashlib
import json
from pathlib import Path
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
carpeta = Path(__file__).resolve().parent
manos = carpeta / "manos"
salida = carpeta / "datos_yolo"
pruebas = carpeta / "pruebas_nuevas"
formato = re.compile(r"(do|re|mi|fa|sol|la|si|fondo)_(?:(hazel|ivan|adrian)_)?(\d+)", re.IGNORECASE)
def revisar(foto, carpeta_etiquetas):
    partes = formato.fullmatch(foto.stem)
    if partes is None:
        raise ValueError("nombre no reconocido")
    nota, persona, numero = partes.groups()
    nota = nota.lower()
    persona = persona.lower() if persona else "anteriores"
    archivo = carpeta_etiquetas / f"{foto.stem}.txt"
    if not archivo.is_file():
        raise ValueError("falta la etiqueta")
    lineas = [linea.strip() for linea in archivo.read_text(encoding="utf-8").splitlines() if linea.strip()]
    if nota == "fondo":
        if lineas:
            raise ValueError("las fotos que no se vean las manos no tendran etiqueta")
    else:
        if len(lineas) != 1:
            raise ValueError("debe haber una sola etiqueta")
        datos = lineas[0].split()
        if len(datos) != 5 or datos[0] != str(notas.index(nota)):
            raise ValueError("la clase no coincide con la nota")
        x, y, ancho, alto = map(float, datos[1:])
        if not all(math.isfinite(v) for v in [x, y, ancho, alto]):
            raise ValueError("coordenadas no validas")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < ancho <= 1 and 0 < alto <= 1):
            raise ValueError("las coordenadas salen del rango")
        if x - ancho / 2 < -0.001 or x + ancho / 2 > 1.001 or y - alto / 2 < -0.001 or y + alto / 2 > 1.001:
            raise ValueError("el rectangulo sale de la imagen")
    return nota, persona, int(numero), archivo
def copiar(foto, etiqueta, grupo):
    shutil.copy2(foto, salida / grupo / "images" / foto.name)
    shutil.copy2(etiqueta, salida / grupo / "labels" / etiqueta.name)
if not (manos / "images").is_dir() or not (manos / "labels").is_dir():
    print("Faltan las carpetas manos/images o manos/labels")
    raise SystemExit
if salida.exists():
    print("Ya existe datos_yolo. Cambiale el nombre o retirala antes de volver a preparar las fotos.")
    raise SystemExit
for grupo in ["train", "val", "test"]:
    (salida / grupo / "images").mkdir(parents=True, exist_ok=True)
    (salida / grupo / "labels").mkdir(parents=True, exist_ok=True)
(pruebas / "images").mkdir(parents=True, exist_ok=True)
(pruebas / "labels").mkdir(parents=True, exist_ok=True)
grupos = {}
conteo = {grupo: {nota: 0 for nota in notas + ["fondo"]} for grupo in ["train", "val", "test"]}
errores = []
huellas = {}
for foto in sorted((manos / "images").glob("*.jpg")):
    try:
        nota, persona, numero, etiqueta = revisar(foto, manos / "labels")
        huella = hashlib.sha256(foto.read_bytes()).hexdigest()
        if huella in huellas:
            raise ValueError("foto igual a " + huellas[huella])
        huellas[huella] = foto.name
        grupos.setdefault((nota, persona), []).append((numero, foto, etiqueta))
    except (ValueError, OSError) as error:
        errores.append(f"{foto.name}: {error}")
for (nota, persona), archivos in grupos.items():
    archivos.sort(key=lambda dato: dato[0])
    cantidad = len(archivos)
    if cantidad >= 5:
        cantidad_val = max(1, round(cantidad * 0.2))
        espacio = min(3, max(0, cantidad - cantidad_val - 2))
    else:
        cantidad_val = 0
        espacio = 0
    limite = cantidad - cantidad_val - espacio
    for numero, foto, etiqueta in archivos[:limite]:
        copiar(foto, etiqueta, "train")
        conteo["train"][nota] += 1
    for numero, foto, etiqueta in archivos[cantidad - cantidad_val:] if cantidad_val else []:
        copiar(foto, etiqueta, "val")
        conteo["val"][nota] += 1
for foto in sorted((pruebas / "images").glob("*.jpg")):
    try:
        nota, persona, numero, etiqueta = revisar(foto, pruebas / "labels")
        huella = hashlib.sha256(foto.read_bytes()).hexdigest()
        if huella in huellas:
            raise ValueError("foto repetida : " + huellas[huella])
        copiar(foto, etiqueta, "test")
        huellas[huella] = "PRUEBA " + foto.name
        conteo["test"][nota] += 1
    except (ValueError, OSError) as error:
        errores.append(f"PRUEBA {foto.name}: {error}")
texto = "path: " + json.dumps(salida.resolve().as_posix(), ensure_ascii=False) + "\n"
texto += "train: train/images\nval: val/images\ntest: test/images\nnames:\n"
for numero, nota in enumerate(notas):
    texto += f"  {numero}: {nota}\n"
(salida / "datos.yaml").write_text(texto, encoding="utf-8")
print("---- Datos  Preparados ----")
print("Nota     Entrenar  Validar  Probar")
for nota in notas:
    print(f"{nota.upper():<8} {conteo['train'][nota]:>5}     {conteo['val'][nota]:>5}    {conteo['test'][nota]:>5}")
print("Fondos:", sum(conteo[grupo]["fondo"] for grupo in conteo))
print("Fotos con problemas:", len(errores))
for error in errores:
    print("REVISAR:", error)
print("Archivo YOLO:", salida / "datos.yaml")
if any(conteo["train"][nota] == 0 or conteo["val"][nota] == 0 for nota in notas):
    print("ATENCION: faltan notas en entrenamiento o validacion. Completa el dataset antes de entrenar.")
if any(conteo["test"][nota] < 10 for nota in notas):
    print("ATENCION: falta una prueba independiente de al menos 10 fotos por nota en pruebas_nuevas.")
print("La validacion automatica es provisional: agrupa fotos consecutivas, pero no confirma sesiones distintas.")
print("Las fotografias originales no fueron modificadas.")
