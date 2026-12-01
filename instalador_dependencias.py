import sys
import subprocess
import shutil
import importlib
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
def instalado(nombre):
    try:
        version(nombre)
        return True
    except PackageNotFoundError:
        return False
def instalar(paquetes, indice=None, forzar=False):
    comando = [sys.executable, "-m", "pip", "install"]
    if forzar:
        comando.append("--force-reinstall")
    comando.extend(paquetes)
    if indice:
        comando.extend(["--index-url", indice])
    print("\nInstalando:", ", ".join(paquetes), flush=True)
    return subprocess.run(comando).returncode == 0
def hay_nvidia():
    programa = shutil.which("nvidia-smi")
    if not programa and sys.platform == "win32":
        ruta = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
        if ruta.exists():
            programa = str(ruta)
    if not programa:
        return False
    try:
        resultado = subprocess.run([programa, "-L"], capture_output=True, text=True, timeout=10)
        return resultado.returncode == 0 and "GPU " in resultado.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
def cuda_disponible():
    if not instalado("torch"):
        return False
    comando = [sys.executable, "-c", "import torch; print(torch.cuda.is_available())"]
    resultado = subprocess.run(comando, capture_output=True, text=True)
    return resultado.returncode == 0 and resultado.stdout.strip().endswith("True")
print("Instalador de dependencias de IA Musical")
print("Python:", sys.version.split()[0])
print("Ejecutable:", sys.executable)
if sys.version_info < (3, 10):
    print("Este proyecto necesita Python 3.10 o superior. Recomendamos Python 3.14.")
    raise SystemExit(1)
if sys.platform != "win32":
    print("Aviso: este proyecto fue desarrollado para Windows.")
nvidia = hay_nvidia() or cuda_disponible()
print("GPU NVIDIA detectada:", "si" if nvidia else "no")
falta_torch = not instalado("torch") or not instalado("torchvision")
if nvidia and not cuda_disponible():
    print("Se necesita una instalacion de PyTorch compatible con CUDA.")
    falta_torch = True
if falta_torch:
    indice = "https://download.pytorch.org/whl/cu126" if nvidia else "https://download.pytorch.org/whl/cpu"
    forzar = nvidia and instalado("torch") and not cuda_disponible()
    if not instalar(["torch", "torchvision"], indice, forzar):
        print("No se pudo instalar PyTorch. Revisa la conexion y la version de Python.")
        raise SystemExit(1)
else:
    print("PyTorch y torchvision ya estan instalados.")
paquetes = ["opencv-python", "mediapipe", "pillow", "cv2-enumerate-cameras", "ultralytics", "numpy", "matplotlib", "pandas", "pyyaml"]
pendientes = [nombre for nombre in paquetes if not instalado(nombre)]
if pendientes:
    if not instalar(pendientes):
        print("No se pudieron instalar todas las bibliotecas.")
        raise SystemExit(1)
else:
    print("Las demas bibliotecas ya estan instaladas.")
modulos = [("torch", "torch"), ("torchvision", "torchvision"), ("opencv-python", "cv2"), ("mediapipe", "mediapipe"), ("pillow", "PIL"), ("cv2-enumerate-cameras", "cv2_enumerate_cameras"), ("ultralytics", "ultralytics"), ("numpy", "numpy"), ("matplotlib", "matplotlib"), ("pandas", "pandas"), ("pyyaml", "yaml")]
errores = []
print("\nComprobando bibliotecas...")
for paquete, modulo in modulos:
    try:
        importlib.import_module(modulo)
        print(paquete, version(paquete), "- correcto")
    except Exception as error:
        errores.append(paquete)
        print(paquete, "- error:", error)
try:
    import tkinter
    if sys.platform == "win32":
        import winsound
    print("tkinter y audio de Windows - correctos")
except Exception as error:
    errores.append("bibliotecas de Windows")
    print("Falta una biblioteca incluida con Python:", error)
if not errores:
    import torch
    print("\nCUDA disponible:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Tarjeta grafica:", torch.cuda.get_device_name(0))
    elif nvidia:
        print("Aviso: hay GPU NVIDIA, pero PyTorch no puede utilizar CUDA.")
    elif not nvidia:
        print("Sin CUDA: la captura y la inferencia pueden funcionar en CPU.")
    if not (Path(__file__).parent / "hand_landmarker.task").exists():
        print("Aviso: falta hand_landmarker.task en esta carpeta.")
    print("\nInstalacion y comprobacion terminadas.")
else:
    print("\nHay bibliotecas con errores:", ", ".join(errores))
    print("Revisa los mensajes anteriores antes de ejecutar el proyecto.")
    raise SystemExit(1)
