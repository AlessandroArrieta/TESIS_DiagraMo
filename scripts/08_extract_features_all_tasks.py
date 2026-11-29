from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_DATA = (
    PROJECT_ROOT
    / "00_original"
    / "clean_data"
)

PARTICIPANTS_FILE = (
    PROJECT_ROOT
    / "01_inventory"
    / "participants_manifest.csv"
)

DISTORTED_FILE = (
    PROJECT_ROOT
    / "00_original"
    / "distorted_data.xlsx"
)

OLD_TSK8_FILE = (
    PROJECT_ROOT
    / "03_features"
    / "TSK8_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "03_features"
    / "all_tasks"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Tareas grafomotoras que compararemos
TASK_NUMBERS = list(
    range(5, 15)
)


EXPECTED_SIGNALS = [
    "x",
    "y",
    "time",
    "pen_status",
    "azimuth",
    "tilt",
    "pressure"
]


EPS = 1e-12


# ============================================================
# 2. FUNCIONES ESTADÍSTICAS
# ============================================================

def safe_divide(a, b):

    if (
        b is None
        or not np.isfinite(b)
        or abs(b) < EPS
    ):
        return np.nan

    return a / b


def iqr(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    q75, q25 = np.percentile(
        values,
        [75, 25]
    )

    return float(
        q75 - q25
    )


def robust_stats(
    values,
    prefix
):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]


    if len(values) == 0:

        return {

            f"{prefix}_mean":
                np.nan,

            f"{prefix}_median":
                np.nan,

            f"{prefix}_std":
                np.nan,

            f"{prefix}_iqr":
                np.nan,

            f"{prefix}_p95":
                np.nan,

            f"{prefix}_npcv":
                np.nan
        }


    median = float(
        np.median(values)
    )


    value_iqr = iqr(
        values
    )


    return {

        f"{prefix}_mean":
            float(
                np.mean(values)
            ),

        f"{prefix}_median":
            median,

        f"{prefix}_std":
            float(
                np.std(values)
            ),

        f"{prefix}_iqr":
            value_iqr,

        f"{prefix}_p95":
            float(
                np.percentile(
                    values,
                    95
                )
            ),

        f"{prefix}_npcv":
            safe_divide(
                value_iqr,
                abs(median)
            )
    }


# ============================================================
# 3. ESTADÍSTICA CIRCULAR
# ============================================================

def circular_stats_degrees(
    values,
    prefix
):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]


    if len(values) == 0:

        return {

            f"{prefix}_circular_mean_deg":
                np.nan,

            f"{prefix}_circular_std":
                np.nan,

            f"{prefix}_resultant_length":
                np.nan
        }


    angles = np.deg2rad(
        values
    )


    sin_mean = np.mean(
        np.sin(angles)
    )


    cos_mean = np.mean(
        np.cos(angles)
    )


    R = np.sqrt(
        sin_mean ** 2
        +
        cos_mean ** 2
    )


    circular_mean = np.arctan2(
        sin_mean,
        cos_mean
    )


    circular_mean_deg = (
        np.rad2deg(
            circular_mean
        )
        % 360
    )


    if R > 0:

        circular_std = np.sqrt(
            -2 * np.log(R)
        )

    else:

        circular_std = np.nan


    return {

        f"{prefix}_circular_mean_deg":
            float(
                circular_mean_deg
            ),

        f"{prefix}_circular_std":
            float(
                circular_std
            ),

        f"{prefix}_resultant_length":
            float(R)
    }


# ============================================================
# 4. ENTROPÍA DE DIRECCIÓN
# ============================================================

def direction_entropy(
    angles_radians,
    bins=8
):

    angles = np.asarray(
        angles_radians,
        dtype=float
    )

    angles = angles[
        np.isfinite(angles)
    ]


    if len(angles) == 0:
        return np.nan


    angles = (
        angles
        +
        2 * np.pi
    ) % (
        2 * np.pi
    )


    counts, _ = np.histogram(

        angles,

        bins=bins,

        range=(
            0,
            2 * np.pi
        )

    )


    if counts.sum() == 0:
        return np.nan


    probabilities = (
        counts
        /
        counts.sum()
    )


    probabilities = probabilities[
        probabilities > 0
    ]


    entropy = -np.sum(

        probabilities
        *
        np.log(
            probabilities
        )

    )


    return float(
        entropy
        /
        np.log(bins)
    )


# ============================================================
# 5. CAMBIOS DEL PERFIL DE VELOCIDAD
# ============================================================

def velocity_changes(
    speed
):

    speed = np.asarray(
        speed,
        dtype=float
    )

    speed = speed[
        np.isfinite(speed)
    ]


    if len(speed) < 3:

        return (
            0,
            np.nan
        )


    ds = np.diff(
        speed
    )


    signs = np.sign(
        ds
    )


    signs = signs[
        signs != 0
    ]


    if len(signs) < 2:

        return (
            0,
            0.0
        )


    changes = int(

        np.sum(

            signs[1:]
            !=
            signs[:-1]

        )

    )


    relative = (

        changes
        /
        (len(signs) - 1)

    )


    return (
        changes,
        float(relative)
    )


# ============================================================
# 6. EXTRACTOR DE 53 FEATURES
# ============================================================

def extract_features(task):

    data = task["data"]


    x = np.asarray(
        data["x"],
        dtype=float
    )

    y = np.asarray(
        data["y"],
        dtype=float
    )

    time = np.asarray(
        data["time"],
        dtype=float
    )

    pressure = np.asarray(
        data["pressure"],
        dtype=float
    )

    tilt = np.asarray(
        data["tilt"],
        dtype=float
    )

    azimuth = np.asarray(
        data["azimuth"],
        dtype=float
    )

    pen_status = np.asarray(
        data["pen_status"],
        dtype=float
    )


    features = {}


    # ========================================================
    # A. TIEMPO
    # ========================================================

    duration = (
        time[-1]
        -
        time[0]
    )


    features[
        "duration_seconds"
    ] = float(duration)


    # ========================================================
    # B. ESPACIALES
    # ========================================================

    dx_all = np.diff(
        x
    )

    dy_all = np.diff(
        y
    )


    step_distance = np.sqrt(
        dx_all ** 2
        +
        dy_all ** 2
    )


    path_length = float(
        np.sum(
            step_distance
        )
    )


    displacement = float(

        np.sqrt(

            (
                x[-1]
                -
                x[0]
            ) ** 2

            +

            (
                y[-1]
                -
                y[0]
            ) ** 2

        )

    )


    features[
        "path_length"
    ] = path_length


    features[
        "displacement"
    ] = displacement


    features[
        "path_efficiency"
    ] = safe_divide(
        displacement,
        path_length
    )


    features[
        "x_range"
    ] = float(
        np.max(x)
        -
        np.min(x)
    )


    features[
        "y_range"
    ] = float(
        np.max(y)
        -
        np.min(y)
    )


    # ========================================================
    # C. VELOCIDAD
    # ========================================================

    dt = np.diff(
        time
    )


    # Permitimos timestamps repetidos,
    # pero esos intervalos no entran
    # en las derivadas.
    valid_dt = (
        dt > EPS
    )


    dx = dx_all[
        valid_dt
    ]

    dy = dy_all[
        valid_dt
    ]

    dt_valid = dt[
        valid_dt
    ]


    vx = (
        dx
        /
        dt_valid
    )


    vy = (
        dy
        /
        dt_valid
    )


    speed = np.sqrt(
        vx ** 2
        +
        vy ** 2
    )


    features.update(
        robust_stats(
            speed,
            "speed"
        )
    )


    features.update(
        robust_stats(
            np.abs(vx),
            "vx_abs"
        )
    )


    features.update(
        robust_stats(
            np.abs(vy),
            "vy_abs"
        )
    )


    # ========================================================
    # D. CAMBIOS EN VELOCIDAD
    # ========================================================

    (
        n_changes,
        relative_changes

    ) = velocity_changes(
        speed
    )


    features[
        "velocity_profile_changes"
    ] = n_changes


    features[
        "velocity_profile_changes_relative"
    ] = relative_changes


    # ========================================================
    # E. DIRECCIÓN
    # ========================================================

    spatial_move = (

        (dx != 0)
        |
        (dy != 0)

    )


    direction = np.arctan2(

        dy[
            spatial_move
        ],

        dx[
            spatial_move
        ]

    )


    if len(direction) > 0:

        direction_deg = (

            np.rad2deg(
                direction
            )
            % 360

        )


        features.update(

            circular_stats_degrees(

                direction_deg,

                "direction"

            )

        )


        features[
            "direction_entropy_8"
        ] = direction_entropy(

            direction,

            bins=8

        )


    else:

        features.update(

            circular_stats_degrees(
                [],
                "direction"
            )

        )


        features[
            "direction_entropy_8"
        ] = np.nan


    # ========================================================
    # F. VELOCIDAD ANGULAR
    # ========================================================

    segment_time = (

        time[:-1][valid_dt]

        +

        time[1:][valid_dt]

    ) / 2


    direction_full = np.arctan2(
        dy,
        dx
    )


    if len(direction_full) > 1:

        direction_unwrapped = np.unwrap(
            direction_full
        )


        dtheta = np.diff(
            direction_unwrapped
        )


        dt_theta = np.diff(
            segment_time
        )


        valid_theta = (
            dt_theta > EPS
        )


        angular_velocity = np.abs(

            dtheta[
                valid_theta
            ]

            /

            dt_theta[
                valid_theta
            ]

        )


    else:

        angular_velocity = (
            np.asarray([])
        )


    features.update(

        robust_stats(

            angular_velocity,

            "angular_velocity"

        )

    )


    # ========================================================
    # G. PRESIÓN
    # ========================================================

    pressure_positive = pressure[
        pressure > 0
    ]


    features.update(

        robust_stats(

            pressure_positive,

            "pressure"

        )

    )


    features[
        "pressure_nonzero_ratio"
    ] = float(

        np.mean(
            pressure > 0
        )

    )


    # ========================================================
    # H. TILT
    # ========================================================

    features.update(

        robust_stats(
            tilt,
            "tilt"
        )

    )


    # ========================================================
    # I. AZIMUTH
    # ========================================================

    features.update(

        circular_stats_degrees(

            azimuth,

            "azimuth"

        )

    )


    # ========================================================
    # J. PEN STATUS
    # ========================================================

    if len(
        pen_status
    ) > 1:

        pen_status_changes = int(

            np.sum(

                pen_status[1:]
                !=
                pen_status[:-1]

            )

        )


    else:

        pen_status_changes = 0


    features[
        "pen_status_changes"
    ] = pen_status_changes


    return features


# ============================================================
# 7. LEER PARTICIPANTES VÁLIDOS
# ============================================================

participants = pd.read_csv(
    PARTICIPANTS_FILE
)


valid_participants = participants[
    participants[
        "valid_participant"
    ] == True
].copy()


valid_participants[
    "group"
] = (
    valid_participants[
        "group"
    ]
    .astype(int)
)


print(
    "=" * 90
)

print(
    "EXTRACCIÓN DE FEATURES TSK5–TSK14"
)

print(
    "=" * 90
)


print(
    "\nParticipantes válidos:",
    len(
        valid_participants
    )
)


print(
    "\nDistribución:"
)


print(

    valid_participants[
        "group"
    ]
    .value_counts()
    .sort_index()

)


# ============================================================
# 8. MAPA DE ARCHIVOS MERGED
# ============================================================

merged_paths = {

    path.name:
        path

    for path
    in CLEAN_DATA.rglob(
        "*_merged.json"
    )

}


print(
    "\nMerged encontrados:",
    len(
        merged_paths
    )
)


# ============================================================
# 9. ARCHIVOS DISTORSIONADOS
# ============================================================

distorted_map = {}


if DISTORTED_FILE.exists():

    distorted_df = pd.read_excel(
        DISTORTED_FILE
    )


    column_map = {

        str(column)
        .strip()
        .lower():
            column

        for column
        in distorted_df.columns

    }


    filename_column = (
        column_map.get(
            "filename"
        )
    )


    label_column = (
        column_map.get(
            "label"
        )
    )


    if filename_column is None:

        raise ValueError(
            "No encontré la columna Filename "
            "en distorted_data.xlsx."
        )


    for _, row in distorted_df.iterrows():

        filename = str(
            row[
                filename_column
            ]
        )


        stem = Path(
            filename
        ).stem


        if (
            label_column
            is not None
        ):

            label = row[
                label_column
            ]

        else:

            label = None


        distorted_map[
            stem
        ] = label


print(
    "Grabaciones distorted cargadas:",
    len(
        distorted_map
    )
)


# ============================================================
# 10. BUSCAR UNA TAREA EN UN MERGED
# ============================================================

def find_task_keys(
    payload,
    task_number
):

    pattern = re.compile(

        rf"_TSK{task_number}"
        rf"(?:\(|-)",

        re.IGNORECASE

    )


    matches = [

        key

        for key
        in payload.keys()

        if pattern.search(
            key
        )

    ]


    return sorted(
        matches
    )


def normalize_recording_name(
    task_key
):

    filename = Path(
        task_key
    ).name


    if filename.lower().endswith(
        ".json"
    ):

        filename = filename[:-5]


    return filename


def parse_task_name(
    task_key
):

    match = re.search(

        r"_TSK\d+"
        r"(?:\([^)]+\))?"
        r"-(.+?)"
        r"(?:_\d+)?"
        r"(?:\.json)?$",

        task_key,

        re.IGNORECASE

    )


    if match is None:

        return None


    return match.group(1)


# ============================================================
# 11. RESULTADOS
# ============================================================

audit_rows = []

features_by_task = {

    task_number: []

    for task_number
    in TASK_NUMBERS

}


error_rows = []


# ============================================================
# 12. RECORRER PARTICIPANTES
# ============================================================

for _, participant in tqdm(

    valid_participants.iterrows(),

    total=len(
        valid_participants
    ),

    desc="Procesando participantes"

):


    participant_id = (
        participant[
            "participant_id"
        ]
    )


    group = int(
        participant[
            "group"
        ]
    )


    merged_filename = (
        participant[
            "merged_file"
        ]
    )


    merged_path = (
        merged_paths.get(
            merged_filename
        )
    )


    if merged_path is None:

        for task_number in TASK_NUMBERS:

            audit_rows.append({

                "participant_id":
                    participant_id,

                "group":
                    group,

                "task_number":
                    task_number,

                "has_task":
                    False,

                "usable":
                    False,

                "exclusion_reason":
                    "merged_file_not_found"

            })

        continue


    try:

        with open(

            merged_path,

            "r",

            encoding="utf-8"

        ) as file:

            payload = json.load(
                file
            )


    except Exception as error:

        for task_number in TASK_NUMBERS:

            audit_rows.append({

                "participant_id":
                    participant_id,

                "group":
                    group,

                "task_number":
                    task_number,

                "has_task":
                    False,

                "usable":
                    False,

                "exclusion_reason":
                    "merged_json_error"

            })


        error_rows.append({

            "participant_id":
                participant_id,

            "task_number":
                None,

            "error":
                str(error)

        })


        continue


    # ========================================================
    # CADA TAREA
    # ========================================================

    for task_number in TASK_NUMBERS:


        matches = find_task_keys(

            payload,

            task_number

        )


        # ----------------------------------------------------
        # TAREA AUSENTE
        # ----------------------------------------------------

        if len(matches) == 0:

            audit_rows.append({

                "participant_id":
                    participant_id,

                "group":
                    group,

                "task_number":
                    task_number,

                "has_task":
                    False,

                "usable":
                    False,

                "exclusion_reason":
                    "missing_task"

            })


            continue


        # Normalmente habrá una sola grabación.
        # Si hay varias, utilizamos la primera y
        # dejamos registrado n_task_matches.

        task_key = matches[0]

        task = payload[
            task_key
        ]


        task_name = parse_task_name(
            task_key
        )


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


        metadata = task.get(
            "meta_data",
            {}
        )


        data = task.get(
            "data",
            {}
        )


        # ----------------------------------------------------
        # SIGNAL CHECK
        # ----------------------------------------------------

        signal_lengths = {}

        all_signals_present = True

        all_finite = True


        for signal in EXPECTED_SIGNALS:


            values = data.get(
                signal
            )


            if not isinstance(
                values,
                list
            ):

                all_signals_present = False

                signal_lengths[
                    signal
                ] = None

                continue


            signal_lengths[
                signal
            ] = len(
                values
            )


            try:

                array = np.asarray(
                    values,
                    dtype=float
                )


                if not np.all(
                    np.isfinite(
                        array
                    )
                ):

                    all_finite = False


            except Exception:

                all_finite = False


        existing_lengths = [

            length

            for length
            in signal_lengths.values()

            if length is not None

        ]


        signals_same_length = (

            len(
                existing_lengths
            )
            ==
            len(
                EXPECTED_SIGNALS
            )

            and

            len(
                set(
                    existing_lengths
                )
            )
            == 1

        )


        if signals_same_length:

            actual_samples = (
                existing_lengths[0]
            )

        else:

            actual_samples = None


        metadata_samples = (
            metadata.get(
                "samples_count"
            )
        )


        metadata_matches = (

            actual_samples
            ==
            metadata_samples

            if actual_samples
            is not None

            else False

        )


        # ----------------------------------------------------
        # TIME CHECK
        # ----------------------------------------------------

        n_dt_zero = np.nan

        n_dt_negative = np.nan

        duration = np.nan


        if (
            all_signals_present
            and
            signals_same_length
            and
            all_finite
            and
            actual_samples is not None
            and
            actual_samples > 1
        ):


            time = np.asarray(

                data[
                    "time"
                ],

                dtype=float

            )


            dt = np.diff(
                time
            )


            n_dt_zero = int(

                np.sum(
                    np.abs(dt)
                    <= EPS
                )

            )


            n_dt_negative = int(

                np.sum(
                    dt < -EPS
                )

            )


            duration = float(

                time[-1]
                -
                time[0]

            )


        # ----------------------------------------------------
        # DECISIÓN DE CALIDAD
        # ----------------------------------------------------

        exclusion_reasons = []


        if is_distorted:

            exclusion_reasons.append(
                "distorted"
            )


        if not all_signals_present:

            exclusion_reasons.append(
                "missing_signal"
            )


        if not signals_same_length:

            exclusion_reasons.append(
                "different_signal_lengths"
            )


        if not all_finite:

            exclusion_reasons.append(
                "nonfinite_signal"
            )


        if (
            actual_samples
            is None
            or
            actual_samples <= 1
        ):

            exclusion_reasons.append(
                "insufficient_samples"
            )


        if (
            np.isfinite(
                n_dt_negative
            )
            and
            n_dt_negative > 0
        ):

            exclusion_reasons.append(
                "negative_dt"
            )


        if (
            np.isfinite(
                duration
            )
            and
            duration <= 0
        ):

            exclusion_reasons.append(
                "invalid_duration"
            )


        usable = (
            len(
                exclusion_reasons
            )
            == 0
        )


        # ----------------------------------------------------
        # AUDIT ROW
        # ----------------------------------------------------

        audit_rows.append({

            "participant_id":
                participant_id,

            "group":
                group,

            "task_number":
                task_number,

            "task_name":
                task_name,

            "has_task":
                True,

            "n_task_matches":
                len(matches),

            "recording_name":
                recording_name,

            "is_distorted":
                is_distorted,

            "distortion_type":
                distortion_type,

            "metadata_samples":
                metadata_samples,

            "actual_samples":
                actual_samples,

            "metadata_matches":
                metadata_matches,

            "all_signals_present":
                all_signals_present,

            "signals_same_length":
                signals_same_length,

            "all_finite":
                all_finite,

            "n_dt_zero":
                n_dt_zero,

            "n_dt_negative":
                n_dt_negative,

            "duration_seconds":
                duration,

            "usable":
                usable,

            "exclusion_reason":
                (
                    "|".join(
                        exclusion_reasons
                    )
                    if exclusion_reasons
                    else ""
                )

        })


        # ----------------------------------------------------
        # FEATURE EXTRACTION
        # ----------------------------------------------------

        if not usable:
            continue


        try:

            features = extract_features(
                task
            )


            feature_row = {

                "participant_id":
                    participant_id,

                "group":
                    group,

                **features

            }


            features_by_task[
                task_number
            ].append(
                feature_row
            )


        except Exception as error:

            error_rows.append({

                "participant_id":
                    participant_id,

                "task_number":
                    task_number,

                "task_key":
                    task_key,

                "error":
                    str(error)

            })


# ============================================================
# 13. AUDITORÍA
# ============================================================

audit_df = pd.DataFrame(
    audit_rows
)


audit_path = (
    OUTPUT_DIR
    / "all_tasks_quality_audit.csv"
)


audit_df.to_csv(

    audit_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 14. GUARDAR FEATURES POR TAREA
# ============================================================

task_feature_dfs = {}

quality_rows = []


for task_number in TASK_NUMBERS:


    task_df = pd.DataFrame(

        features_by_task[
            task_number
        ]

    )


    if task_df.empty:

        task_feature_dfs[
            task_number
        ] = task_df

        continue


    task_df = task_df.sort_values(
        "participant_id"
    ).reset_index(
        drop=True
    )


    task_feature_dfs[
        task_number
    ] = task_df


    csv_path = (

        OUTPUT_DIR
        /
        f"TSK{task_number}_features.csv"

    )


    xlsx_path = (

        OUTPUT_DIR
        /
        f"TSK{task_number}_features.xlsx"

    )


    task_df.to_csv(

        csv_path,

        index=False,

        encoding="utf-8-sig"

    )


    task_df.to_excel(

        xlsx_path,

        index=False

    )


    # --------------------------------------------------------
    # QUALITY CHECK FEATURES
    # --------------------------------------------------------

    feature_columns = [

        column

        for column
        in task_df.columns

        if column
        not in [
            "participant_id",
            "group"
        ]

    ]


    total_missing = int(

        task_df[
            feature_columns
        ]
        .isna()
        .sum()
        .sum()

    )


    numeric = task_df[
        feature_columns
    ].select_dtypes(
        include=np.number
    )


    total_infinite = int(

        np.isinf(
            numeric
        )
        .sum()
        .sum()

    )


    constant_features = [

        column

        for column
        in feature_columns

        if task_df[
            column
        ].nunique(
            dropna=True
        )
        <= 1

    ]


    quality_rows.append({

        "task_number":
            task_number,

        "n_rows":
            len(
                task_df
            ),

        "n_features":
            len(
                feature_columns
            ),

        "missing_values":
            total_missing,

        "infinite_values":
            total_infinite,

        "constant_features":
            len(
                constant_features
            ),

        "constant_feature_names":
            "|".join(
                constant_features
            )

    })


feature_quality_df = pd.DataFrame(
    quality_rows
)


feature_quality_path = (

    OUTPUT_DIR
    / "task_feature_quality.csv"

)


feature_quality_df.to_csv(

    feature_quality_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 15. RESUMEN POR TAREA
# ============================================================

summary_rows = []


for task_number in TASK_NUMBERS:


    subset = audit_df[

        audit_df[
            "task_number"
        ]
        ==
        task_number

    ]


    present = subset[

        subset[
            "has_task"
        ]
        ==
        True

    ]


    usable = subset[

        subset[
            "usable"
        ]
        ==
        True

    ]


    task_names = (

        present[
            "task_name"
        ]
        .dropna()
        .unique()
        .tolist()

    )


    task_name = (

        task_names[0]

        if len(
            task_names
        ) > 0

        else None

    )


    summary_rows.append({

        "task_number":
            task_number,

        "task_name":
            task_name,

        "valid_participants_total":
            len(
                valid_participants
            ),

        "has_task":
            int(
                len(
                    present
                )
            ),

        "missing_task":
            int(
                (
                    subset[
                        "has_task"
                    ]
                    ==
                    False
                ).sum()
            ),

        "distorted":
            int(
                present[
                    "is_distorted"
                ]
                .fillna(False)
                .sum()
            ),

        "recordings_with_zero_dt":
            int(
                (
                    present[
                        "n_dt_zero"
                    ]
                    .fillna(0)
                    >
                    0
                ).sum()
            ),

        "recordings_with_negative_dt":
            int(
                (
                    present[
                        "n_dt_negative"
                    ]
                    .fillna(0)
                    >
                    0
                ).sum()
            ),

        "usable":
            int(
                len(
                    usable
                )
            ),

        "group0_usable":
            int(
                (
                    usable[
                        "group"
                    ]
                    ==
                    0
                ).sum()
            ),

        "group1_usable":
            int(
                (
                    usable[
                        "group"
                    ]
                    ==
                    1
                ).sum()
            ),

        "median_duration_seconds":
            (
                usable[
                    "duration_seconds"
                ]
                .median()
            )

    })


summary_df = pd.DataFrame(
    summary_rows
)


# Añadir información de calidad de features
summary_df = summary_df.merge(

    feature_quality_df,

    on="task_number",

    how="left"

)


summary_path = (

    OUTPUT_DIR
    / "task_extraction_summary.csv"

)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 16. LONG DATASET
# ============================================================

long_rows = []


for (
    task_number,
    task_df

) in task_feature_dfs.items():


    if task_df.empty:
        continue


    temp = task_df.copy()


    temp.insert(
        2,
        "task_number",
        task_number
    )


    task_name_series = summary_df.loc[

        summary_df[
            "task_number"
        ]
        ==
        task_number,

        "task_name"

    ]


    task_name = (

        task_name_series.iloc[0]

        if len(
            task_name_series
        ) > 0

        else None

    )


    temp.insert(
        3,
        "task_name",
        task_name
    )


    long_rows.append(
        temp
    )


all_tasks_long = pd.concat(

    long_rows,

    ignore_index=True

)


long_path = (

    OUTPUT_DIR
    / "all_tasks_features_long.csv"

)


all_tasks_long.to_csv(

    long_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 17. MATRIZ DE DISPONIBILIDAD
# ============================================================

participant_matrix = (

    audit_df

    .pivot(

        index=[
            "participant_id",
            "group"
        ],

        columns="task_number",

        values="usable"

    )

    .fillna(False)

    .astype(bool)

)


participant_matrix.columns = [

    f"TSK{column}_usable"

    for column
    in participant_matrix.columns

]


participant_matrix = (
    participant_matrix
    .reset_index()
)


task_columns = [

    f"TSK{task_number}_usable"

    for task_number
    in TASK_NUMBERS

]


participant_matrix[
    "n_usable_tasks"
] = (

    participant_matrix[
        task_columns
    ]
    .sum(
        axis=1
    )

)


participant_matrix[
    "all_TSK5_TSK14_usable"
] = (

    participant_matrix[
        task_columns
    ]
    .all(
        axis=1
    )

)


matrix_path = (

    OUTPUT_DIR
    / "task_participant_matrix.csv"

)


participant_matrix.to_csv(

    matrix_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 18. COHORTE COMÚN
# ============================================================

common_cohort = participant_matrix[

    participant_matrix[
        "all_TSK5_TSK14_usable"
    ]
    ==
    True

].copy()


common_path = (

    OUTPUT_DIR
    / "common_cohort_TSK5_TSK14.csv"

)


common_cohort.to_csv(

    common_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 19. COMPROBAR TSK8 ANTERIOR
# ============================================================

tsk8_validation = "NO COMPARADO"


if (
    OLD_TSK8_FILE.exists()
    and
    8 in task_feature_dfs
    and
    not task_feature_dfs[8].empty
):


    old_tsk8 = pd.read_csv(
        OLD_TSK8_FILE
    )


    new_tsk8 = (
        task_feature_dfs[8]
        .copy()
    )


    old_tsk8 = (
        old_tsk8
        .set_index(
            "participant_id"
        )
        .sort_index()
    )


    new_tsk8 = (
        new_tsk8
        .set_index(
            "participant_id"
        )
        .sort_index()
    )


    same_ids = (

        old_tsk8.index.equals(
            new_tsk8.index
        )

    )


    common_features = [

        column

        for column
        in old_tsk8.columns

        if (
            column != "group"
            and
            column in new_tsk8.columns
        )

    ]


    if same_ids:

        numeric_equal = np.allclose(

            old_tsk8[
                common_features
            ].to_numpy(
                dtype=float
            ),

            new_tsk8[
                common_features
            ].to_numpy(
                dtype=float
            ),

            rtol=1e-10,

            atol=1e-10,

            equal_nan=True

        )


        group_equal = np.array_equal(

            old_tsk8[
                "group"
            ].to_numpy(),

            new_tsk8[
                "group"
            ].to_numpy()

        )


        if (
            numeric_equal
            and
            group_equal
        ):

            tsk8_validation = (
                "OK - coincide con extracción anterior"
            )

        else:

            tsk8_validation = (
                "WARNING - valores diferentes"
            )

    else:

        tsk8_validation = (
            "WARNING - participantes diferentes"
        )


# ============================================================
# 20. ERRORES
# ============================================================

errors_df = pd.DataFrame(
    error_rows
)


errors_path = (

    OUTPUT_DIR
    / "extraction_errors.csv"

)


if not errors_df.empty:

    errors_df.to_csv(

        errors_path,

        index=False,

        encoding="utf-8-sig"

    )


# ============================================================
# 21. EXCEL RESUMEN
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "all_tasks_extraction_results.xlsx"

)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    summary_df.to_excel(

        writer,

        sheet_name="Task_Summary",

        index=False

    )


    feature_quality_df.to_excel(

        writer,

        sheet_name="Feature_Quality",

        index=False

    )


    participant_matrix.to_excel(

        writer,

        sheet_name="Participant_Matrix",

        index=False

    )


    common_cohort.to_excel(

        writer,

        sheet_name="Common_Cohort",

        index=False

    )


# ============================================================
# 22. RESULTADOS
# ============================================================

print(
    "\n\n"
    + "=" * 110
)

print(
    "RESUMEN DE EXTRACCIÓN TSK5–TSK14"
)

print(
    "=" * 110
)


columns_to_show = [

    "task_number",
    "task_name",
    "has_task",
    "distorted",
    "recordings_with_zero_dt",
    "recordings_with_negative_dt",
    "usable",
    "group0_usable",
    "group1_usable",
    "missing_values",
    "constant_features"

]


print(

    summary_df[
        columns_to_show
    ]
    .to_string(
        index=False
    )

)


print(
    "\n"
    + "=" * 80
)

print(
    "COHORTE COMÚN"
)

print(
    "=" * 80
)


print(
    "\nParticipantes con TSK5–TSK14 "
    "todas utilizables:",
    len(
        common_cohort
    )
)


if len(
    common_cohort
) > 0:

    print(
        "\nDistribución de clases:"
    )


    print(

        common_cohort[
            "group"
        ]
        .value_counts()
        .sort_index()

    )


print(
    "\nValidación contra TSK8 anterior:"
)

print(
    tsk8_validation
)


print(
    "\nErrores de extracción:",
    len(
        errors_df
    )
)


print(
    "\nArchivos generados en:"
)

print(
    OUTPUT_DIR
)


print(
    "\nEXTRACCIÓN FINALIZADA"
)