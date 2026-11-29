from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_DATA = PROJECT_ROOT / "00_original" / "clean_data"
INVENTORY_DIR = PROJECT_ROOT / "01_inventory"
OUTPUT_DIR = PROJECT_ROOT / "02_clean"

OUTPUT_DIR.mkdir(exist_ok=True)

PARTICIPANTS_FILE = INVENTORY_DIR / "participants_manifest.csv"

EPS = 1e-12


# ============================================================
# LEER PARTICIPANTES
# ============================================================

participants = pd.read_csv(PARTICIPANTS_FILE)

valid_participants = participants[
    participants["valid_participant"] == True
].copy()

print("=" * 70)
print("AUDITORÍA DE TSK8")
print("=" * 70)

print("\nParticipantes válidos:", len(valid_participants))


# ============================================================
# FUNCIONES
# ============================================================

def find_tsk8(payload):

    for key in payload.keys():

        if re.search(r"_TSK8(?:\(|-)", key):
            return key, payload[key]

    return None, None


def get_length(values):

    if isinstance(values, list):
        return len(values)

    return None


# ============================================================
# AUDITAR
# ============================================================

rows = []

for _, participant in tqdm(
    valid_participants.iterrows(),
    total=len(valid_participants),
    desc="Auditando TSK8"
):

    participant_id = participant["participant_id"]

    merged_file = CLEAN_DATA / participant["merged_file"]

    if not merged_file.exists():
        continue

    with open(merged_file, "r", encoding="utf-8") as f:
        payload = json.load(f)


    task_key, task = find_tsk8(payload)

    # --------------------------------------------------------
    # Participante sin TSK8
    # --------------------------------------------------------

    if task is None:

        rows.append({
            "participant_id": participant_id,
            "group": participant["group"],
            "has_TSK8": False
        })

        continue


    metadata = task.get("meta_data", {})
    data = task.get("data", {})


    # --------------------------------------------------------
    # Extraer señales
    # --------------------------------------------------------

    signals = [
        "x",
        "y",
        "time",
        "pen_status",
        "azimuth",
        "tilt",
        "pressure"
    ]

    lengths = {
        signal: get_length(data.get(signal))
        for signal in signals
    }


    existing_lengths = [
        value
        for value in lengths.values()
        if value is not None
    ]


    all_signals_present = (
        len(existing_lengths) == len(signals)
    )


    signals_same_length = (
        len(set(existing_lengths)) == 1
        if existing_lengths
        else False
    )


    actual_samples = (
        existing_lengths[0]
        if signals_same_length
        else None
    )


    metadata_samples = metadata.get("samples_count")


    metadata_matches = (
        actual_samples == metadata_samples
        if actual_samples is not None
        else False
    )


    # --------------------------------------------------------
    # ANALIZAR TIME
    # --------------------------------------------------------

    time = np.asarray(
        data.get("time", []),
        dtype=float
    )


    if len(time) > 1:

        dt = np.diff(time)

        positive_dt = dt[dt > EPS]

        zero_dt = np.abs(dt) <= EPS

        negative_dt = dt < -EPS


        n_positive_dt = int(
            np.sum(dt > EPS)
        )

        n_zero_dt = int(
            np.sum(zero_dt)
        )

        n_negative_dt = int(
            np.sum(negative_dt)
        )


        min_dt = float(
            np.min(dt)
        )

        max_dt = float(
            np.max(dt)
        )


        if len(positive_dt) > 0:

            median_positive_dt = float(
                np.median(positive_dt)
            )

            estimated_fs = (
                1 / median_positive_dt
            )

        else:

            median_positive_dt = np.nan
            estimated_fs = np.nan


        duration = float(
            time[-1] - time[0]
        )


        monotonic_nondecreasing = bool(
            np.all(dt >= -EPS)
        )


        # Guardar algunos índices problemáticos
        bad_indices = np.where(
            dt <= EPS
        )[0]

        first_bad_indices = (
            bad_indices[:10].tolist()
        )


        bad_examples = []

        for idx in first_bad_indices:

            bad_examples.append(
                f"{idx}: "
                f"{time[idx]:.6f} -> "
                f"{time[idx + 1]:.6f}"
            )


    else:

        n_positive_dt = 0
        n_zero_dt = 0
        n_negative_dt = 0

        min_dt = np.nan
        max_dt = np.nan
        median_positive_dt = np.nan
        estimated_fs = np.nan
        duration = np.nan

        monotonic_nondecreasing = False

        bad_examples = []


    # --------------------------------------------------------
    # PEN STATUS
    # --------------------------------------------------------

    pen_status = np.asarray(
        data.get("pen_status", [])
    )


    if len(pen_status) > 0:

        unique_status, counts = np.unique(
            pen_status,
            return_counts=True
        )

        pen_status_summary = "; ".join(
            f"{status}:{count}"
            for status, count
            in zip(unique_status, counts)
        )

    else:

        pen_status_summary = None


    # --------------------------------------------------------
    # DECISIÓN PRELIMINAR
    # --------------------------------------------------------

    #
    # IMPORTANTE:
    #
    # - NO excluimos por metadata mismatch
    # - permitimos dt == 0 por ahora
    # - solo marcamos como problemático un retroceso real
    #

    preliminary_usable = (

        all_signals_present

        and signals_same_length

        and n_negative_dt == 0

    )


    # --------------------------------------------------------
    # GUARDAR
    # --------------------------------------------------------

    rows.append({

        "participant_id":
            participant_id,

        "group":
            participant["group"],

        "has_TSK8":
            True,

        "task_key":
            task_key,

        "metadata_samples_count":
            metadata_samples,

        "actual_samples":
            actual_samples,

        "metadata_matches_actual":
            metadata_matches,

        "all_signals_present":
            all_signals_present,

        "signals_same_length":
            signals_same_length,

        "duration_seconds":
            duration,

        "n_dt_positive":
            n_positive_dt,

        "n_dt_zero":
            n_zero_dt,

        "n_dt_negative":
            n_negative_dt,

        "min_dt":
            min_dt,

        "max_dt":
            max_dt,

        "median_positive_dt":
            median_positive_dt,

        "estimated_sampling_rate_hz":
            estimated_fs,

        "time_monotonic_nondecreasing":
            monotonic_nondecreasing,

        "first_time_anomalies":
            " | ".join(bad_examples),

        "pen_status":
            pen_status_summary,

        "preliminary_usable":
            preliminary_usable
    })


# ============================================================
# DATAFRAME
# ============================================================

audit = pd.DataFrame(rows)


# ============================================================
# GUARDAR
# ============================================================

output_csv = OUTPUT_DIR / "TSK8_audit.csv"

audit.to_csv(
    output_csv,
    index=False,
    encoding="utf-8-sig"
)


output_excel = OUTPUT_DIR / "TSK8_audit.xlsx"

audit.to_excel(
    output_excel,
    index=False
)


# ============================================================
# RESUMEN
# ============================================================

with_tsk8 = audit[
    audit["has_TSK8"] == True
]


print("\n" + "=" * 70)
print("RESULTADOS")
print("=" * 70)

print(
    "\nParticipantes válidos totales:",
    len(audit)
)

print(
    "Con TSK8:",
    len(with_tsk8)
)

print(
    "Sin TSK8:",
    (~audit["has_TSK8"]).sum()
)


print("\nDistribución de grupos con TSK8:")

print(
    with_tsk8["group"]
    .value_counts()
    .sort_index()
)


print("\nMetadata samples_count diferente de longitud real:")

print(
    (
        with_tsk8["metadata_matches_actual"]
        == False
    ).sum()
)


print("\nTimestamps repetidos (dt = 0):")

print(
    (
        with_tsk8["n_dt_zero"]
        > 0
    ).sum()
)


print("\nTimestamps con retroceso real (dt < 0):")

print(
    (
        with_tsk8["n_dt_negative"]
        > 0
    ).sum()
)


print("\nUsables preliminarmente:")

usable = with_tsk8[
    with_tsk8["preliminary_usable"]
    == True
]

print(len(usable))


print("\nDistribución por grupo de usables:")

print(
    usable["group"]
    .value_counts()
    .sort_index()
)


# ============================================================
# MOSTRAR CASOS CON PROBLEMAS TEMPORALES
# ============================================================

problems = with_tsk8[
    (
        (with_tsk8["n_dt_zero"] > 0)
        |
        (with_tsk8["n_dt_negative"] > 0)
    )
]


if len(problems) > 0:

    print("\n" + "=" * 70)
    print("CASOS CON ANOMALÍAS TEMPORALES")
    print("=" * 70)

    print(

        problems[
            [
                "participant_id",
                "group",
                "n_dt_zero",
                "n_dt_negative",
                "min_dt",
                "first_time_anomalies"
            ]
        ].to_string(index=False)

    )


print("\nArchivo generado:")
print(output_csv)

print(output_excel)

print("\nAUDITORÍA FINALIZADA")