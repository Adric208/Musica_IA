from pathlib import Path
carpeta = Path(__file__).parent / "manos"
fotos = carpeta / "images"
etiquetas = carpeta / "labels"
notas = ["do", "re", "mi", "fa", "sol", "la", "si"]
personas = ["hazel", "ivan", "adrian"]
conteo = {nota: 0 for nota in notas}
por_persona = {persona: 0 for persona in personas}
por_persona["sin_nombre"] = 0
fondos = 0
errores = 0
print("Conteo de fotos")
for foto in sorted(fotos.glob("*.jpg")):
    archivo = etiquetas / f"{foto.stem}.txt"
    partes = foto.stem.split("_")
    nota_archivo = partes[0].lower()
    persona = partes[1].lower() if len(partes) >= 3 and partes[1].lower() in personas else "sin_nombre"
    if not archivo.exists():
        errores += 1
        print("Falta etiqueta:", foto.name)
        continue
    try:
        lineas = [linea.strip() for linea in archivo.read_text(encoding="utf-8").splitlines() if linea.strip()]
        if nota_archivo == "fondo" and not lineas:
            fondos += 1
            por_persona[persona] += 1
            continue
        if len(lineas) != 1:
            raise ValueError("Debe tener una sola anotacion")
        datos = lineas[0].split()
        if len(datos) != 5:
            raise ValueError("Formato incorrecto")
        numero = int(datos[0])
        valores = list(map(float, datos[1:]))
        if numero not in range(len(notas)) or nota_archivo != notas[numero]:
            raise ValueError("La nota no coincide")
        if not all(0 <= valor <= 1 for valor in valores) or valores[2] <= 0 or valores[3] <= 0:
            raise ValueError("Coordenadas incorrectas")
        if valores[0] - valores[2] / 2 < 0 or valores[0] + valores[2] / 2 > 1 or valores[1] - valores[3] / 2 < 0 or valores[1] + valores[3] / 2 > 1:
            raise ValueError("El cuadro queda fuera de la imagen")
        conteo[notas[numero]] += 1
        por_persona[persona] += 1
    except (ValueError, OSError) as error:
        errores += 1
        print("Problema en", foto.name, "-", error)
print("\nFotos por nota")
for nota in notas:
    print(f"{nota.upper()}: {conteo[nota]}")
    if conteo[nota] < 70:
        print(f"  Faltan {70 - conteo[nota]} para la meta inicial")
print("\nFotos por participante (incluye fondos)")
for persona, cantidad in por_persona.items():
    print(f"{persona.capitalize()}: {cantidad}")
print("Fondos:", fondos)
print("Total de notas:", sum(conteo.values()))
print("Archivos con problemas:", errores)
print("Revision terminada")
