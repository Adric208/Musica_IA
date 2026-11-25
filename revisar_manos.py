import cv2
from pathlib import Path
carpeta = Path(__file__).parent / "manos"
fotos = carpeta / "images"
etiquetas = carpeta / "labels"
notas = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]
personas = ["hazel", "ivan", "adrian"]
imagenes = sorted(fotos.glob("*.jpg"))
if not imagenes:
    print("No hay fotografias en manos/images")
    raise SystemExit
numero = 0
cv2.namedWindow("Revisar manos", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Revisar manos", 960, 540)
while True:
    foto = cv2.imread(str(imagenes[numero]))
    if foto is None:
        print("No se pudo abrir:", imagenes[numero].name)
        imagenes.pop(numero)
        if not imagenes:
            break
        numero %= len(imagenes)
        continue
    alto, ancho = foto.shape[:2]
    archivo = etiquetas / f"{imagenes[numero].stem}.txt"
    partes = imagenes[numero].stem.split("_")
    persona = partes[1].capitalize() if len(partes) >= 3 and partes[1].lower() in personas else "Sin asignar"
    if archivo.exists():
        lineas = archivo.read_text(encoding="utf-8").splitlines()
        if not any(linea.strip() for linea in lineas):
            cv2.putText(foto, "FONDO SIN MANO", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        for linea in lineas:
            try:
                datos = linea.split()
                if len(datos) != 5:
                    raise ValueError("Formato incorrecto")
                clase = int(datos[0])
                cx, cy, w, h = map(float, datos[1:])
                x1 = int((cx - w / 2) * ancho)
                y1 = int((cy - h / 2) * alto)
                x2 = int((cx + w / 2) * ancho)
                y2 = int((cy + h / 2) * alto)
                nota = notas[clase] if 0 <= clase < len(notas) else "DESCONOCIDA"
                cv2.rectangle(foto, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(foto, nota, (max(0, x1), max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            except ValueError:
                print("Etiqueta incorrecta:", archivo.name)
    else:
        cv2.putText(foto, "SIN ETIQUETA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    texto = f"{numero + 1}/{len(imagenes)}  {imagenes[numero].name}  Persona: {persona}"
    cv2.rectangle(foto, (0, alto - 38), (ancho, alto), (20, 20, 20), -1)
    cv2.putText(foto, texto, (10, alto - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
    cv2.imshow("Revisar manos", foto)
    tecla = cv2.waitKey(0) & 0xFF
    if tecla == 27:
        break
    if tecla == ord("d"):
        numero = (numero + 1) % len(imagenes)
    if tecla == ord("a"):
        numero = (numero - 1) % len(imagenes)
cv2.destroyAllWindows()
