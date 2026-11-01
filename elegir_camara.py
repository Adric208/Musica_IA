import cv2
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from cv2_enumerate_cameras import enumerate_cameras
def elegir_camara():
    opciones = []
    for sistema, tipo in [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)]:
        try:
            for dato in enumerate_cameras(tipo):
                opciones.append({"nombre": dato.name, "numero": dato.index, "tipo": dato.backend, "sistema": sistema})
        except Exception as error:
            print("No se encontro ninguna camara:", error)
    if not opciones:
        print("No se encontraron camaras")
        return None, None, None
    camara = None
    elegida = None
    persona = None
    funcionando = False
    abierto = True
    ventana = tk.Tk()
    ventana.title("IA Musical - Camara e integrante")
    ventana.geometry("850x735")
    ventana.configure(bg="#181b22")
    ventana.resizable(False, False)
    tk.Label(ventana, text="Preparar captura", bg="#181b22", fg="white", font=("Arial", 20, "bold")).pack(pady=(17, 5))
    tk.Label(ventana, text="Elige tu camara y comprueba la imagen", bg="#181b22", fg="#b9c2d0", font=("Arial", 11)).pack(pady=(0, 10))
    nombres = [f"{dato['nombre']} - {dato['sistema']}" for dato in opciones]
    lista = ttk.Combobox(ventana, values=nombres, width=75, state="readonly")
    lista.pack(pady=5)
    espacio = tk.Frame(ventana, bg="#090b0f", width=790, height=415)
    espacio.pack(pady=10)
    espacio.pack_propagate(False)
    vista = tk.Label(espacio, text="Cargando camara...", bg="#090b0f", fg="white", font=("Arial", 13))
    vista.pack(fill="both", expand=True)
    estado = tk.Label(ventana, text="", bg="#181b22", fg="#b9c2d0", font=("Arial", 11))
    estado.pack(pady=3)
    tk.Label(ventana, text="¿Quien va a tomar las fotos?", bg="#181b22", fg="white", font=("Arial", 12, "bold")).pack(pady=(11, 5))
    personas = ttk.Combobox(ventana, values=["Hazel", "Ivan", "Adrian"], width=28, state="readonly")
    personas.pack(pady=3)
    tk.Label(ventana, text="Integrante que tomara las fotos", bg="#181b22", fg="#b9c2d0", font=("Arial", 10)).pack(pady=(3, 4))
    def cambiar(event=None):
        nonlocal camara, funcionando
        if camara is not None:
            camara.release()
        funcionando = False
        vista.config(image="", text="Abriendo camara")
        vista.image = None
        dato = opciones[lista.current()]
        camara = cv2.VideoCapture(dato["numero"], dato["tipo"])
        if camara.isOpened():
            estado.config(text="Probando " + dato["nombre"], fg="#b9c2d0")
        else:
            estado.config(text="No se pudo abrir esta camara", fg="#ff9292")
    def mostrar():
        nonlocal funcionando
        if not abierto:
            return
        if camara is not None and camara.isOpened():
            bien, foto = camara.read()
            if bien:
                funcionando = not (foto.mean() < 5 and foto.std() < 3)
                estado.config(text="Camara lista" if funcionando else "La imagen esta negra. Prueba otra opcion", fg="#8be0a4" if funcionando else "#ff9292")
                foto = cv2.flip(foto, 1)
                foto = cv2.cvtColor(foto, cv2.COLOR_BGR2RGB)
                imagen = Image.fromarray(foto)
                imagen.thumbnail((760, 400))
                imagen = ImageTk.PhotoImage(imagen)
                vista.config(image=imagen, text="")
                vista.image = imagen
            else:
                funcionando = False
                estado.config(text="La camara no entrega imagen", fg="#ff9292")
        ventana.after(40, mostrar)
    def continuar():
        nonlocal abierto, elegida, persona
        if not funcionando:
            messagebox.showwarning("Sin imagen", "Selecciona una camara que muestre imagen.")
            return
        if not personas.get():
            messagebox.showwarning("Falta nombre", "Que integrante tomara las fotos")
            return
        elegida = opciones[lista.current()]
        persona = personas.get().lower()
        abierto = False
        ventana.destroy()
    def cerrar():
        nonlocal abierto, camara
        abierto = False
        if camara is not None:
            camara.release()
        camara = None
        ventana.destroy()
    tk.Button(ventana, text="Comenzar a capturar", command=continuar, bg="#3983e3", fg="white", activebackground="#2a6fc5", activeforeground="white", font=("Arial", 12, "bold"), padx=24, pady=8, relief="flat").pack(pady=10)
    lista.bind("<<ComboboxSelected>>", cambiar)
    ventana.protocol("WM_DELETE_WINDOW", cerrar)
    primera = next((i for i, dato in enumerate(opciones) if "obs virtual camera" in dato["nombre"].lower()), 0)
    lista.current(primera)
    cambiar()
    mostrar()
    ventana.mainloop()
    return (camara, elegida["nombre"], persona) if elegida is not None else (None, None, None)
if __name__ == "__main__":
    camara, nombre, persona = elegir_camara()
    if camara is not None:
        print("Camara:", nombre)
        print("Participante:", persona.capitalize())
        camara.release()
