from pathlib import Path
import json
import re


# ============================================================
# 1. RUTAS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

possible_clean_paths = [
    PROJECT_ROOT / "00_original" / "clean_data",
    PROJECT_ROOT / "data" / "clean_data",
    PROJECT_ROOT / "clean_data",
]

CLEAN_DATA = None

for path in possible_clean_paths:
    if path.exists():
        CLEAN_DATA = path
        break

if CLEAN_DATA is None:
    raise FileNotFoundError(
        "No encontré la carpeta clean_data. "
        "Revisa dónde la colocaste."
    )


# ============================================================
# 2. BUSCAR TODOS LOS MERGED JSON
# ============================================================

merged_files = list(CLEAN_DATA.rglob("*_merged.json"))

print("=" * 60)
print("REVISIÓN DE CLEAN_DATA")
print("=" * 60)

print(f"\nCarpeta encontrada:")
print(CLEAN_DATA)

print(f"\nArchivos *_merged.json encontrados: {len(merged_files)}")


if len(merged_files) == 0:
    raise ValueError("No se encontraron archivos *_merged.json.")


# ============================================================
# 3. ABRIR SOLO EL PRIMER PARTICIPANTE
# ============================================================

file = merged_files[0]

print(f"\nAnalizando ejemplo:")
print(file.name)

with open(file, "r", encoding="utf-8") as f:
    data = json.load(f)


# ============================================================
# 4. MOSTRAR ESTRUCTURA GENERAL
# ============================================================

print("\nClaves principales encontradas:")

for key in data.keys():
    print("  -", key)


# ============================================================
# 5. IDENTIFICAR PARTICIPANTE
# ============================================================

participant_id = file.stem.replace("_merged", "")

print(f"\nParticipant ID: {participant_id}")


# ============================================================
# 6. IDENTIFICAR DATOS COGNITIVOS
# ============================================================

cognitive_keys = [
    key for key in data.keys()
    if key.endswith("_cognitive_test_data")
]

if cognitive_keys:

    cognitive_key = cognitive_keys[0]

    cognitive = data[cognitive_key]

    # normalmente viene como lista de un elemento
    if isinstance(cognitive, list) and len(cognitive) > 0:
        cognitive = cognitive[0]

    print("\nDatos cognitivos encontrados: SÍ")

    print("group:",
          cognitive.get("group"))

    print("age:",
          cognitive.get("age"))

    print("sex_female:",
          cognitive.get("sex_female"))

    print("class:",
          cognitive.get("class"))

    print("flag_to_omit_total:",
          cognitive.get("flag_to_omit_total"))

else:
    print("\nDatos cognitivos encontrados: NO")


# ============================================================
# 7. IDENTIFICAR TAREAS
# ============================================================

task_keys = [
    key for key in data.keys()
    if re.search(r"_TSK\d+", key)
]

print(f"\nNúmero de tareas grafomotoras encontradas: {len(task_keys)}")

for task in task_keys:
    print("  -", task)


# ============================================================
# 8. INSPECCIONAR UNA TAREA
# ============================================================

if task_keys:

    first_task_key = task_keys[0]
    task = data[first_task_key]

    print("\nEjemplo de tarea:")
    print(first_task_key)

    metadata = task.get("meta_data", {})
    signal_data = task.get("data", {})

    print("\nMetadata:")
    print(metadata)

    print("\nSeñales disponibles:")

    for signal_name, values in signal_data.items():

        if isinstance(values, list):
            print(
                f"  {signal_name}: "
                f"{len(values)} muestras"
            )

        else:
            print(
                f"  {signal_name}: "
                f"{type(values)}"
            )


print("\n" + "=" * 60)
print("REVISIÓN COMPLETADA")
print("=" * 60)