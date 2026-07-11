import sys

def check_import(name, alias=None):
    try:
        mod = __import__(alias if alias else name)
        version = getattr(mod, '__version__', 'desconocida')
        print(f"{name}: v{version}")
        return True
    except ImportError:
        print(f"{name}: NO INSTALADO")
        return False

print(f"Python: {sys.version}\n")
print("Verificando dependencias:\n")

checks = [
    check_import("pandas"),
    check_import("numpy"),
    check_import("sklearn"),
    check_import("torch"),
    check_import("transformers"),
    check_import("matplotlib"),
]

# Verificar GPU (solo informativo)
import torch
if torch.cuda.is_available():
    print(f"\nGPU disponible: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("\nGPU NO disponible. Se usará CPU para entrenamientos.")

if all(checks):
    print("\nSetup completo. Listo para ejecutar el pipeline.")
else:
    print("\nFaltan dependencias. Revisa los errores arriba.")