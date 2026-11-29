from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 1. RUTAS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_existing_path(candidates):

    for path in candidates:
        if path.exists():
            return path

    return None


CLEAN_DATA = find_existing_path([
    PROJECT_ROOT / "00_original" / "clean_data",
    PROJECT_ROOT / "data" / "clean_data",
    PROJECT_ROOT / "clean_data",
])


DISTORTED_FILE = find_existing_path([
    PROJECT_ROOT / "00_original" / "distorted_data.xlsx",
    PROJECT_ROOT / "info" / "distorted_data.xlsx",
    PROJECT_ROOT / "distorted_data.xlsx",
])


OUTPUT_DIR = PROJECT_ROOT / "01_inventory"
OUTPUT_DIR.mkdir(exist_ok=True)


if CLEAN_DATA is None:
    raise FileNotFoundError(
        "No se encontró la carpeta clean_data."
    )


# ============================================================
# 2. LEER LISTA DE ARCHIVOS DISTORSIONADOS
# ============================================================

distorted_map = {}

if DISTORTED_FILE is not None:

    distorted_df = pd.read_excel(DISTORTED_FILE)

    print("\nArchivo distorted_data.xlsx encontrado.")

    for _, row in distorted_df.iterrows():

        filename = str(row["Filename"])
        label = str(row["Label"])

        # Eliminamos la extensión .svc
        stem = Path(filename).stem

        distorted_map[stem] = label

    print(
        f"Archivos problemáticos registrados: "
        f"{len(distorted_map)}"
    )

else:

    print("\nADVERTENCIA:")
    print("No se encontró distorted_data.xlsx.")
    print("El análisis continuará sin esa información.")


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def get_cognitive_data(payload, participant_id):

    exact_key = f"{participant_id}_cognitive_test_data"

    if exact_key in payload:
        value = payload[exact_key]

    else:

        candidates = [
            key for key in payload.keys()
            if key.endswith("_cognitive_test_data")
        ]

        if not candidates:
            return {}

        value = payload[candidates[0]]

    if isinstance(value, list):

        if len(value) > 0 and isinstance(value[0], dict):
            return value[0]

        return {}

    if isinstance(value, dict):
        return value

    return {}


def parse_task_name(key):

    match = re.search(
        r"_TSK(\d+)"
        r"(?:\([^)]+\))?"
        r"-(.+?)"
        r"(?:_(\d+))?"
        r"(?:\.json)?$",
        key,
        re.IGNORECASE
    )

    if match is None:
        return None

    task_number = int(match.group(1))
    task_name = match.group(2)
    version = match.group(3)

    return task_number, task_name, version


def normalize_recording_name(key):

    filename = Path(key).name

    if filename.lower().endswith(".json"):
        filename = filename[:-5]

    return filename


# ============================================================
# 4. BUSCAR PARTICIPANTES
# ============================================================

merged_files = sorted(
    CLEAN_DATA.rglob("*_merged.json")
)

print("\n" + "=" * 65)
print("CONSTRUYENDO INVENTARIO")
print("=" * 65)

print(f"\nArchivos merged encontrados: {len(merged_files)}")


# ============================================================
# 5. TABLAS QUE VAMOS A CREAR
# ============================================================

participant_rows = []
recording_rows = []
error_rows = []


# ============================================================
# 6. RECORRER PARTICIPANTE POR PARTICIPANTE
# ============================================================

for file in tqdm(
    merged_files,
    desc="Procesando participantes"
):

    participant_from_filename = (
        file.stem.replace("_merged", "")
    )

    try:

        with open(
            file,
            "r",
            encoding="utf-8"
        ) as f:

            payload = json.load(f)

    except Exception as error:

        error_rows.append({
            "file": str(file),
            "error": str(error)
        })

        continue


    # --------------------------------------------------------
    # Datos cognitivos
    # --------------------------------------------------------

    cognitive = get_cognitive_data(
        payload,
        participant_from_filename
    )


    participant_id = cognitive.get(
        "id_participant",
        participant_from_filename
    )

    group = cognitive.get("group")
    flag_omit = cognitive.get(
        "flag_to_omit_total"
    )


    # Participante considerado válido según criterios oficiales
    valid_group = group in [0, 1]

    valid_participant = (
        valid_group
        and flag_omit == 0
    )


    # --------------------------------------------------------
    # Identificar tareas
    # --------------------------------------------------------

    task_keys = [
        key
        for key in payload.keys()
        if re.search(r"_TSK\d+", key)
    ]


    participant_rows.append({

        "participant_id":
            participant_id,

        "group":
            group,

        "age":
            cognitive.get("age"),

        "sex_female":
            cognitive.get("sex_female"),

        "class":
            cognitive.get("class"),

        "special_care_type":
            cognitive.get("special_care_type"),

        "group_problems_flag_to_omit":
            cognitive.get(
                "group_problems_flag_to_omit"
            ),

        "non_czech_language_flag_to_omit":
            cognitive.get(
                "non_czech_language_flag_to_omit"
            ),

        "special_care_type_not_relevant_flag_to_omit":
            cognitive.get(
                "special_care_type_not_relevant_flag_to_omit"
            ),

        "care_type_missing_flag_to_omit":
            cognitive.get(
                "care_type_missing_flag_to_omit"
            ),

        "flag_to_omit_total":
            flag_omit,

        "valid_participant":
            valid_participant,

        "n_tasks":
            len(task_keys),

        "merged_file":
            file.name
    })


    # --------------------------------------------------------
    # Procesar cada tarea
    # --------------------------------------------------------

    for task_key in task_keys:

        parsed = parse_task_name(task_key)

        if parsed is None:
            continue

        task_number, task_name, version = parsed

        task = payload.get(task_key, {})

        metadata = task.get(
            "meta_data",
            {}
        )

        signal_data = task.get(
            "data",
            {}
        )


        # ----------------------------------------------------
        # Señales esperadas
        # ----------------------------------------------------

        expected_signals = [
            "x",
            "y",
            "time",
            "pen_status",
            "azimuth",
            "tilt",
            "pressure"
        ]


        signal_lengths = {}

        for signal in expected_signals:

            values = signal_data.get(signal)

            if isinstance(values, list):
                signal_lengths[signal] = len(values)

            else:
                signal_lengths[signal] = None


        valid_lengths = [
            length
            for length in signal_lengths.values()
            if length is not None
        ]


        all_signals_present = (
            len(valid_lengths)
            == len(expected_signals)
        )


        same_length = (
            len(set(valid_lengths)) == 1
            if valid_lengths
            else False
        )


        samples_count = metadata.get(
            "samples_count"
        )


        if (
            valid_lengths
            and samples_count is not None
        ):

            metadata_matches = (
                valid_lengths[0]
                == samples_count
            )

        else:

            metadata_matches = False


        signal_lengths_ok = (
            all_signals_present
            and same_length
            and metadata_matches
        )


        # ----------------------------------------------------
        # Tiempo
        # ----------------------------------------------------

        time = signal_data.get(
            "time",
            []
        )


        if (
            isinstance(time, list)
            and len(time) > 1
        ):

            duration = (
                float(time[-1])
                - float(time[0])
            )

            dt = np.diff(
                np.asarray(
                    time,
                    dtype=float
                )
            )


            time_strictly_increasing = bool(
                np.all(dt > 0)
            )


            positive_dt = dt[
                dt > 0
            ]


            if len(positive_dt) > 0:

                median_dt = float(
                    np.median(
                        positive_dt
                    )
                )

                sampling_rate_median = (
                    1 / median_dt
                )

            else:

                median_dt = np.nan
                sampling_rate_median = np.nan


        else:

            duration = np.nan
            median_dt = np.nan
            sampling_rate_median = np.nan
            time_strictly_increasing = False


        # ----------------------------------------------------
        # Distorted data
        # ----------------------------------------------------

        recording_name = (
            normalize_recording_name(
                task_key
            )
        )


        is_distorted = (
            recording_name
            in distorted_map
        )


        distortion_type = (
            distorted_map.get(
                recording_name
            )
        )


        # ----------------------------------------------------
        # Candidato inicial
        # ----------------------------------------------------

        candidate_for_analysis = (

            valid_participant

            and signal_lengths_ok

            and time_strictly_increasing

            and not is_distorted

        )


        # ----------------------------------------------------
        # Guardar fila
        # ----------------------------------------------------

        recording_rows.append({

            "participant_id":
                participant_id,

            "group":
                group,

            "task_number":
                task_number,

            "task_name":
                task_name,

            "version":
                version,

            "recording_name":
                recording_name,

            "samples_count":
                samples_count,

            "duration_seconds":
                duration,

            "median_dt":
                median_dt,

            "sampling_rate_median_hz":
                sampling_rate_median,

            "len_x":
                signal_lengths["x"],

            "len_y":
                signal_lengths["y"],

            "len_time":
                signal_lengths["time"],

            "len_pen_status":
                signal_lengths["pen_status"],

            "len_azimuth":
                signal_lengths["azimuth"],

            "len_tilt":
                signal_lengths["tilt"],

            "len_pressure":
                signal_lengths["pressure"],

            "all_signals_present":
                all_signals_present,

            "signal_lengths_ok":
                signal_lengths_ok,

            "time_strictly_increasing":
                time_strictly_increasing,

            "is_distorted":
                is_distorted,

            "distortion_type":
                distortion_type,

            "flag_to_omit_total":
                flag_omit,

            "valid_participant":
                valid_participant,

            "candidate_for_analysis":
                candidate_for_analysis,

            "merged_file":
                file.name
        })


# ============================================================
# 7. CREAR DATAFRAMES
# ============================================================

participants_df = pd.DataFrame(
    participant_rows
)

recordings_df = pd.DataFrame(
    recording_rows
)

errors_df = pd.DataFrame(
    error_rows
)


# ============================================================
# 8. RESUMEN POR TAREA
# ============================================================

if not recordings_df.empty:

    summary_rows = []

    for (
        task_number,
        task_name
    ), subset in recordings_df.groupby(
        ["task_number", "task_name"]
    ):

        summary_rows.append({

            "task_number":
                task_number,

            "task_name":
                task_name,

            "participants":
                subset[
                    "participant_id"
                ].nunique(),

            "group_0":
                int(
                    (
                        subset["group"]
                        == 0
                    ).sum()
                ),

            "group_1":
                int(
                    (
                        subset["group"]
                        == 1
                    ).sum()
                ),

            "valid_participants":
                int(
                    subset[
                        "valid_participant"
                    ].sum()
                ),

            "distorted":
                int(
                    subset[
                        "is_distorted"
                    ].sum()
                ),

            "invalid_signals":
                int(
                    (
                        ~subset[
                            "signal_lengths_ok"
                        ]
                    ).sum()
                ),

            "candidates_for_analysis":
                int(
                    subset[
                        "candidate_for_analysis"
                    ].sum()
                ),

        })


    task_summary_df = pd.DataFrame(
        summary_rows
    ).sort_values(
        "task_number"
    )

else:

    task_summary_df = pd.DataFrame()


# ============================================================
# 9. GUARDAR RESULTADOS
# ============================================================

participants_path = (
    OUTPUT_DIR
    / "participants_manifest.csv"
)

recordings_path = (
    OUTPUT_DIR
    / "recordings_manifest.csv"
)

task_summary_path = (
    OUTPUT_DIR
    / "task_summary.csv"
)


participants_df.to_csv(
    participants_path,
    index=False,
    encoding="utf-8-sig"
)

recordings_df.to_csv(
    recordings_path,
    index=False,
    encoding="utf-8-sig"
)

task_summary_df.to_csv(
    task_summary_path,
    index=False,
    encoding="utf-8-sig"
)


if not errors_df.empty:

    errors_df.to_csv(
        OUTPUT_DIR
        / "errors.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 10. TAMBIÉN GUARDAR EN EXCEL
# ============================================================

excel_path = (
    OUTPUT_DIR
    / "dataset_inventory.xlsx"
)

with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    participants_df.to_excel(
        writer,
        sheet_name="Participants",
        index=False
    )

    recordings_df.to_excel(
        writer,
        sheet_name="Recordings",
        index=False
    )

    task_summary_df.to_excel(
        writer,
        sheet_name="Tasks",
        index=False
    )


# ============================================================
# 11. RESUMEN EN CONSOLA
# ============================================================

print("\n")
print("=" * 65)
print("RESUMEN DEL DATASET")
print("=" * 65)


print(
    "\nParticipantes encontrados:",
    len(participants_df)
)


if not participants_df.empty:

    print(
        "Participantes group = 0:",
        (participants_df["group"] == 0).sum()
    )

    print(
        "Participantes group = 1:",
        (participants_df["group"] == 1).sum()
    )

    print(
        "Participantes válidos:",
        participants_df[
            "valid_participant"
        ].sum()
    )

    print(
        "Participantes sin tareas:",
        (
            participants_df["n_tasks"]
            == 0
        ).sum()
    )


print(
    "\nRegistros de tareas:",
    len(recordings_df)
)


if not recordings_df.empty:

    print(
        "Archivos distorted:",
        recordings_df[
            "is_distorted"
        ].sum()
    )

    print(
        "Señales inválidas:",
        (
            ~recordings_df[
                "signal_lengths_ok"
            ]
        ).sum()
    )

    print(
        "Candidatos para análisis:",
        recordings_df[
            "candidate_for_analysis"
        ].sum()
    )


print("\nResumen por tarea:")
print(
    task_summary_df.to_string(
        index=False
    )
)


print("\nArchivos generados:")

print(participants_path)
print(recordings_path)
print(task_summary_path)
print(excel_path)


print("\n" + "=" * 65)
print("PROCESO FINALIZADO")
print("=" * 65)