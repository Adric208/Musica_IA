
import cv2
import csv
import json
import math
from pathlib import Path
carpeta = Path(__file__).resolve().parent
fotos = carpeta / "manos" / "images"
etiquetas = carpeta / "manos" / "labels"
reportes = carpeta / "reportes"
reportes.mkdir(exist_ok=True)
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
conteo = {nota: 0 for nota in notas}
conteo["fondo"] = 0
buenas = {nota: 0 for nota in conteo}
problemas = []
lista = []
if not fotos.exists() or not etiquetas.exists():
    print("No se encontraron las carpetas images y labels")
    raise SystemExit
for foto in sorted(fotos.glob("*.jpg")):
    nombre = foto.stem
    nota = next((n for n in notas + ["fondo"] if nombre.startswith(n + "_")), None)
    error = []
    if nota is None:
        error.append("Nombre de archivo no reconocido")
    else:
        conteo[nota] += 1
    imagen = cv2.imread(str(foto))
    if imagen is None:
        error.append("No se puede leer la imagen")
    archivo = etiquetas / f"{nombre}.txt"
    if not archivo.exists():
        error.append("Falta archivo de etiqueta")
    else:
        try:
            lineas = archivo.read_text(encoding="utf-8").splitlines()
            lineas = [linea.strip() for linea in lineas if linea.strip()]
            if nota == "fondo":
                if lineas:
                    error.append("El fondo tiene una etiqueta")
            elif not lineas:
                error.append("La etiqueta esta vacia")
            elif len(lineas) != 1:
                error.append("Se esperaba una sola mano")
            else:
                datos = lineas[0].split()
                if len(datos) != 5:
                    error.append("La etiqueta no tiene cinco valores")
                else:
                    clase = int(datos[0])
                    x, y, w, h = map(float, datos[1:])
                    if nota in notas and clase != notas.index(nota):
                        error.append("La clase no coincide con la nota")
                    if not all(math.isfinite(v) for v in (x, y, w, h)):
                        error.append("Hay coordenadas no validas")
                    elif w <= 0 or h <= 0:
                        error.append("El cuadro tiene tamaño incorrecto")
                    elif x - w / 2 < -0.00001 or y - h / 2 < -0.00001 or x + w / 2 > 1.00001 or y + h / 2 > 1.00001:
                        error.append("El cuadro queda fuera de la imagen")
        except (ValueError, OSError) as fallo:
            error.append("Error leyendo la etiqueta: " + str(fallo))
    estado = "Revisar" if error else "Correcta"
    lista.append({"foto": foto.name, "nota": nota or "desconocida", "estado": estado, "problema": "; ".join(error)})
    if error:
        problemas.append(f"{foto.name}: {'; '.join(error)}")
    elif nota is not None:
        buenas[nota] += 1
for archivo in sorted(etiquetas.glob("*.txt")):
    if not (fotos / f"{archivo.stem}.jpg").exists():
        problemas.append(f"{archivo.name}: No tiene fotografia correspondiente")
total = sum(conteo.values())
validas = sum(buenas.values())
texto = ["REPORTE DEL DATASET DE MANOS", "=" * 40, f"Total de fotografias: {total}", f"Fotografias correctas: {validas}", f"Fotografias por revisar: {total - validas}", "", "FOTOGRAFIAS POR CLASE"]
for nota in notas + ["fondo"]:
    texto.append(f"{nota.upper()}: {conteo[nota]} registradas, {buenas[nota]} correctas")
texto.extend(["", "PROBLEMAS ENCONTRADOS"])
texto.extend(problemas if problemas else ["No se encontraron problemas"])
(reportes / "revision_manos.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
with open(reportes / "lista_manos.csv", "w", newline="", encoding="utf-8-sig") as archivo:
    escritor = csv.DictWriter(archivo, fieldnames=["foto", "nota", "estado", "problema"])
    escritor.writeheader()
    escritor.writerows(lista)
resumen = {"clases": notas, "total_fotos": total, "fotos_correctas": validas, "fotos_por_revisar": total - validas, "conteo": conteo, "correctas": buenas, "carpetas": {"images": "manos/images", "labels": "manos/labels"}}
(reportes / "resumen_manos.json").write_text(json.dumps(resumen, indent=4, ensure_ascii=False), encoding="utf-8")
print("Revision terminada")
print("Total:", total)
print("Correctas:", validas)
print("Por revisar:", total - validas)
print("Reportes guardados en:", reportes)
w