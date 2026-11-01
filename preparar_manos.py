import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
carpeta = Path(__file__).resolve().parent
manos = carpeta / "manos"
pruebas = carpeta / "pruebas_nuevas"
salida = carpeta / "datos_yolo"
registro_archivo = salida / "registro.json"
formato = re.compile(r"(do|re|mi|fa|sol|la|si|fondo)_(?:(hazel|ivan|adrian)_)?(\d+)", re.IGNORECASE)
def datos_nombre(foto):
    partes = formato.fullmatch(foto.stem)
    if partes is None:
        raise ValueError("nombre no reconocido")
    nota, persona, numero = partes.groups()
    return nota.lower(), (persona or "anteriores").lower(), int(numero)
def firma(archivo):
    dato = archivo.stat()
    return [dato.st_size, dato.st_mtime_ns]
def huella(archivo):
    calculo = hashlib.sha256()
    with archivo.open("rb") as entrada:
        for bloque in iter(lambda: entrada.read(1024 * 1024), b""):
            calculo.update(bloque)
    return calculo.hexdigest()
def revisar(foto, etiqueta):
    nota, persona, numero = datos_nombre(foto)
    if not etiqueta.is_file():
        raise ValueError("falta el archivo txt")
    lineas = [linea.strip() for linea in etiqueta.read_text(encoding="utf-8").splitlines() if linea.strip()]
    if nota == "fondo":
        if lineas:
            raise ValueError("una foto de fondo debe tener el txt vacio")
    else:
        if len(lineas) != 1:
            raise ValueError("debe haber exactamente una etiqueta")
        valores = lineas[0].split()
        if len(valores) != 5 or valores[0] != str(notas.index(nota)):
            raise ValueError("la nota y la clase no coinciden")
        x, y, ancho, alto = map(float, valores[1:])
        if not all(math.isfinite(v) for v in [x, y, ancho, alto]):
            raise ValueError("hay coordenadas no validas")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < ancho <= 1 and 0 < alto <= 1):
            raise ValueError("coordenadas fuera de rango")
        if x - ancho / 2 < -0.001 or x + ancho / 2 > 1.001 or y - alto / 2 < -0.001 or y + alto / 2 > 1.001:
            raise ValueError("el recuadro sale de la imagen")
    return nota, persona, numero
def destino(grupo, foto):
    return salida / grupo / "images" / foto.name, salida / grupo / "labels" / (foto.stem + ".txt")
def preparar():
    if not (manos / "images").is_dir() or not (manos / "labels").is_dir():
        print("Faltan manos/images o manos/labels")
        return
    for origen in [pruebas / "images", pruebas / "labels"]:
        origen.mkdir(parents=True, exist_ok=True)
    if registro_archivo.is_file():
        try:
            registro = json.loads(registro_archivo.read_text(encoding="utf-8"))
            if registro.get("version") != 1:
                raise ValueError("version desconocida")
            anteriores = registro["archivos"]
            print("Registro encontrado. Se revisaran solo cambios en los archivos.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print("No se pudo abrir registro.json:", error)
            print("No se modifico el dataset. Haz una copia y revisa el registro.")
            return
    else:
        anteriores = {}
        print("Primer uso del registro: se verificaran los originales una vez.")
    fotos_manos = sorted((manos / "images").glob("*.jpg"))
    nombres_manos = {foto.name.lower() for foto in fotos_manos}
    fotos_prueba = sorted((pruebas / "images").glob("*.jpg"))
    archivos = [("manos", foto, manos / "labels" / (foto.stem + ".txt")) for foto in fotos_manos]
    archivos += [("prueba", foto, pruebas / "labels" / (foto.stem + ".txt")) for foto in fotos_prueba]
    nombres = {tipo + "/" + foto.name for tipo, foto, etiqueta in archivos}
    desaparecidos = sorted(set(anteriores) - nombres)
    if desaparecidos:
        print("ATENCION: faltan originales que figuraban en el registro:")
        for nombre in desaparecidos[:15]:
            print(" -", nombre)
        print("No se modifico el dataset. Restaura los archivos o revisa el registro.")
        return
    base = {}
    for grupo in ["train", "val", "test"]:
        for foto in (salida / grupo / "images").glob("*.jpg"):
            if foto.name in base:
                print("ERROR: la misma foto aparece en dos grupos:", foto.name)
                return
            base[foto.name] = grupo
    if not anteriores and base:
        print("Se conservaran los grupos existentes en datos_yolo, sin mover fotos.")
    limite_train = {}
    inicio_val = {}
    numeros_train = {}
    for nombre, grupo in base.items():
        if grupo not in ["train", "val"]:
            continue
        try:
            nota, persona, numero = datos_nombre(Path(nombre))
        except ValueError:
            continue
        clave = (nota, persona)
        if grupo == "train":
            numeros_train.setdefault(clave, []).append(numero)
        else:
            inicio_val[clave] = min(numero, inicio_val.get(clave, float("inf")))
    for clave, numeros in numeros_train.items():
        anteriores_val = [numero for numero in numeros if numero < inicio_val.get(clave, float("inf"))]
        if anteriores_val:
            limite_train[clave] = max(anteriores_val)
    grupos_iniciales = {}
    for tipo, foto, etiqueta in archivos:
        if tipo != "manos":
            continue
        try:
            nota, persona, numero = datos_nombre(foto)
        except ValueError:
            continue
        grupos_iniciales.setdefault((nota, persona), []).append((numero, foto.name))
    separacion_inicial = {}
    if not base and not anteriores:
        for clave, lista in grupos_iniciales.items():
            lista.sort()
            cantidad = len(lista)
            validar = max(1, round(cantidad * 0.2)) if cantidad >= 5 else 0
            espacio = min(3, max(0, cantidad - validar - 2)) if validar else 0
            for posicion, (numero, nombre) in enumerate(lista):
                separacion_inicial[nombre] = "val" if validar and posicion >= cantidad - validar else "reservado" if espacio and cantidad - validar - espacio <= posicion < cantidad - validar else "train"
    errores = []
    nuevos = []
    huellas = {}
    for clave, dato in anteriores.items():
        if dato.get("huella"):
            huellas.setdefault(dato["huella"], clave)
    for tipo, foto, etiqueta in archivos:
        clave = tipo + "/" + foto.name
        anterior = anteriores.get(clave)
        if tipo == "prueba" and (foto.name.lower() in nombres_manos or base.get(foto.name) in ["train", "val"]):
            errores.append(f"{clave}: ese nombre ya figura en desarrollo; las pruebas deben ser independientes")
            continue
        try:
            imagen_firma = firma(foto)
            etiqueta_firma = firma(etiqueta)
            if anterior and anterior["foto"] == imagen_firma and anterior["etiqueta"] == etiqueta_firma:
                grupo = anterior["grupo"]
                if grupo == "reservado":
                    continue
                foto_destino, etiqueta_destino = destino(grupo, foto)
                if foto_destino.is_file() and etiqueta_destino.is_file() and firma(foto_destino) == imagen_firma and firma(etiqueta_destino) == etiqueta_firma:
                    continue
            nota, persona, numero = revisar(foto, etiqueta)
            resumen = huella(foto)
            repetida = huellas.get(resumen)
            if repetida is not None and repetida != clave:
                raise ValueError("foto exactamente igual a " + repetida)
            huellas[resumen] = clave
            if anterior:
                grupo = anterior["grupo"]
                if tipo == "prueba" and resumen != anterior["huella"]:
                    raise ValueError("una foto de prueba ya registrada no se debe reemplazar")
            elif tipo == "prueba":
                grupo = "test"
            elif foto.name in base:
                grupo = base[foto.name]
                if grupo == "test":
                    raise ValueError("la prueba no debe aparecer tambien en manos")
            elif foto.name in separacion_inicial:
                grupo = separacion_inicial[foto.name]
            elif limite_train.get((nota, persona), -1) < numero < inicio_val.get((nota, persona), float("inf")) and (nota, persona) in inicio_val and (nota, persona) in limite_train:
                grupo = "reservado"
            else:
                grupo = "train"
            nuevos.append((clave, foto, etiqueta, grupo, imagen_firma, etiqueta_firma, resumen))
        except (ValueError, OSError, KeyError) as error:
            errores.append(f"{clave}: {error}")
    if errores:
        print("Se encontraron", len(errores), "problemas. No se copio nada:")
        for error in errores[:25]:
            print(" -", error)
        return
    for grupo in ["train", "val", "test"]:
        (salida / grupo / "images").mkdir(parents=True, exist_ok=True)
        (salida / grupo / "labels").mkdir(parents=True, exist_ok=True)
    cantidad_nueva = 0
    cantidad_actualizada = 0
    cantidad_importada = 0
    tipo_registro_viejo = {clave: True for clave in anteriores}
    for clave, foto, etiqueta, grupo, imagen_firma, etiqueta_firma, resumen in nuevos:
        estaba_en_salida = False
        if grupo != "reservado":
            foto_destino, etiqueta_destino = destino(grupo, foto)
            estaba_en_salida = foto_destino.is_file() and etiqueta_destino.is_file() and firma(foto_destino) == imagen_firma and firma(etiqueta_destino) == etiqueta_firma
            if not estaba_en_salida:
                shutil.copy2(foto, foto_destino)
                shutil.copy2(etiqueta, etiqueta_destino)
        anteriores[clave] = {"grupo": grupo, "foto": imagen_firma, "etiqueta": etiqueta_firma, "huella": resumen}
        if tipo_registro_viejo.get(clave, False):
            cantidad_actualizada += 1
        elif estaba_en_salida or grupo == "reservado" and not tipo_registro_viejo:
            cantidad_importada += 1
        else:
            cantidad_nueva += 1
    texto = "path: " + json.dumps(salida.resolve().as_posix(), ensure_ascii=False) + "\n"
    texto += "train: train/images\nval: val/images\ntest: test/images\nnames:\n"
    for numero, nota in enumerate(notas):
        texto += f"  {numero}: {nota}\n"
    yaml = salida / "datos.yaml"
    if not yaml.is_file() or yaml.read_text(encoding="utf-8") != texto:
        yaml.write_text(texto, encoding="utf-8")
    if nuevos or not registro_archivo.is_file():
        registro = {"version": 1, "archivos": anteriores}
        temporal = salida / "registro.json.tmp"
        temporal.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporal, registro_archivo)
    conteo = {grupo: {nota: 0 for nota in notas + ["fondo"]} for grupo in ["train", "val", "test", "reservado"]}
    for clave, dato in anteriores.items():
        nota, persona, numero = datos_nombre(Path(clave.split("/", 1)[1]))
        conteo[dato["grupo"]][nota] += 1
    print("=== DATASET ACTUALIZADO ===")
    print("Nuevos:", cantidad_nueva, "| Ya existentes registrados:", cantidad_importada, "| Actualizados:", cantidad_actualizada)
    print("Sin volver a leer ni copiar:", len(anteriores) - len(nuevos))
    print("Nota     Entrenar  Validar  Probar")
    for nota in notas:
        print(f"{nota.upper():<8} {conteo['train'][nota]:>5}     {conteo['val'][nota]:>5}    {conteo['test'][nota]:>5}")
    print("Fondos de entrenamiento:", conteo["train"]["fondo"])
    print("Fotos separadas por precaucion:", sum(conteo["reservado"].values()))
    print("Archivo YOLO:", yaml)
    if any(conteo["train"][nota] == 0 or conteo["val"][nota] == 0 for nota in notas):
        print("ATENCION: alguna nota no tiene fotos suficientes en train o val.")
    if any(conteo["test"][nota] < 10 for nota in notas):
        print("ATENCION: faltan al menos 10 pruebas independientes por nota.")
    print("Las divisiones existentes NO cambiaron. No se modificaron las fotos originales.")
if __name__ == "__main__":
    preparar()
