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

CLEAN_DATA = PROJECT_ROOT / "00_original" / "clean_data"

AUDIT_FILE = (
    PROJECT_ROOT
    / "02_clean"
    / "TSK8_audit.csv"
)

PARTICIPANTS_FILE = (
    PROJECT_ROOT
    / "01_inventory"
    / "participants_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "03_features"
)

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. CONSTANTES
# ============================================================

EPS = 1e-12


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def safe_divide(a, b):
    """
    División segura.
    """

    if (
        b is None
        or not np.isfinite(b)
        or abs(b) < EPS
    ):
        return np.nan

    return a / b


def iqr(values):
    """
    Rango intercuartílico.
    """

    values = np.asarray(values, dtype=float)

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    q75, q25 = np.percentile(
        values,
        [75, 25]
    )

    return q75 - q25


def robust_stats(values, prefix):
    """
    Genera estadísticas descriptivas robustas.
    """

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_iqr": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_npcv": np.nan
        }

    median = np.median(values)

    value_iqr = iqr(values)

    return {

        f"{prefix}_mean":
            float(np.mean(values)),

        f"{prefix}_median":
            float(median),

        f"{prefix}_std":
            float(np.std(values)),

        f"{prefix}_iqr":
            float(value_iqr),

        f"{prefix}_p95":
            float(np.percentile(
                values,
                95
            )),

        # Non-parametric coefficient
        # of variation = IQR / median
        f"{prefix}_npcv":
            safe_divide(
                value_iqr,
                abs(median)
            )
    }


# ============================================================
# 4. ESTADÍSTICAS CIRCULARES
# ============================================================

def circular_stats_degrees(values, prefix):
    """
    Estadísticas para variables angulares
    expresadas en grados.
    """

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


    angles = np.deg2rad(values)

    sin_mean = np.mean(
        np.sin(angles)
    )

    cos_mean = np.mean(
        np.cos(angles)
    )


    # Longitud resultante
    R = np.sqrt(
        sin_mean ** 2
        +
        cos_mean ** 2
    )


    # Promedio circular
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


    # Desviación circular
    if R > 0:

        circular_std = np.sqrt(
            -2 * np.log(R)
        )

    else:

        circular_std = np.nan


    return {

        f"{prefix}_circular_mean_deg":
            float(circular_mean_deg),

        f"{prefix}_circular_std":
            float(circular_std),

        f"{prefix}_resultant_length":
            float(R)
    }


# ============================================================
# 5. ENTROPÍA DE DIRECCIONES
# ============================================================

def direction_entropy(
    angles_radians,
    bins=8
):
    """
    Entropía normalizada de las direcciones
    del movimiento.

    0 = movimiento concentrado
    1 = direcciones muy dispersas
    """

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
        range=(0, 2 * np.pi)
    )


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
        np.log(probabilities)
    )


    max_entropy = np.log(bins)


    return float(
        entropy / max_entropy
    )


# ============================================================
# 6. CAMBIOS EN PERFIL DE VELOCIDAD
# ============================================================

def velocity_changes(speed):
    """
    Aproximación al número de cambios
    del perfil de velocidad.
    """

    speed = np.asarray(
        speed,
        dtype=float
    )

    speed = speed[
        np.isfinite(speed)
    ]


    if len(speed) < 3:
        return 0, np.nan


    ds = np.diff(speed)


    # ignorar variaciones prácticamente cero
    signs = np.sign(ds)

    signs = signs[
        signs != 0
    ]


    if len(signs) < 2:
        return 0, 0.0


    changes = np.sum(
        signs[1:]
        !=
        signs[:-1]
    )


    relative = (
        changes
        /
        (len(signs) - 1)
    )


    return (
        int(changes),
        float(relative)
    )


# ============================================================
# 7. BUSCAR TSK8
# ============================================================

def find_tsk8(payload):

    for key in payload.keys():

        if re.search(
            r"_TSK8(?:\(|-)",
            key
        ):

            return (
                key,
                payload[key]
            )

    return None, None


# ============================================================
# 8. EXTRAER FEATURES DE UNA SEÑAL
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
    # A. CARACTERÍSTICAS TEMPORALES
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
    # B. MOVIMIENTO ESPACIAL
    # ========================================================

    dx_all = np.diff(x)
    dy_all = np.diff(y)


    step_distance = np.sqrt(
        dx_all ** 2
        +
        dy_all ** 2
    )


    path_length = np.sum(
        step_distance
    )


    displacement = np.sqrt(
        (x[-1] - x[0]) ** 2
        +
        (y[-1] - y[0]) ** 2
    )


    features[
        "path_length"
    ] = float(path_length)


    features[
        "displacement"
    ] = float(displacement)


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

    dt = np.diff(time)


    #
    # Esta condición resuelve los 5 participantes
    # que tienen timestamps repetidos.
    #
    # dt == 0 se ignora SOLO para las derivadas.
    #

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
    # D. CAMBIOS DEL PERFIL DE VELOCIDAD
    # ========================================================

    n_changes, relative_changes = (
        velocity_changes(
            speed
        )
    )


    features[
        "velocity_profile_changes"
    ] = n_changes


    features[
        "velocity_profile_changes_relative"
    ] = relative_changes


    # ========================================================
    # E. DIRECCIÓN DEL MOVIMIENTO
    # ========================================================

    spatial_move = (
        (dx != 0)
        |
        (dy != 0)
    )


    direction = np.arctan2(
        dy[spatial_move],
        dx[spatial_move]
    )


    if len(direction) > 0:

        direction_deg = (
            np.rad2deg(direction)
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

    #
    # Tiempo medio de cada segmento de velocidad
    #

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

        direction_unwrapped = (
            np.unwrap(
                direction_full
            )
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
            dtheta[valid_theta]
            /
            dt_theta[valid_theta]
        )


    else:

        angular_velocity = (
            np.array([])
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

    #
    # En esta primera versión usamos presión > 0.
    #
    # Esto evita incluir los ceros asociados a momentos
    # donde el lápiz no ejerce presión.
    #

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

    #
    # Por ahora NO interpretamos semánticamente
    # los códigos de pen_status.
    #
    # Solo medimos cuántos cambios existen.
    #

    if len(pen_status) > 1:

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


    # ========================================================
    # DEVOLVER
    # ========================================================

    return features


# ============================================================
# 9. CARGAR AUDITORÍA
# ============================================================

audit = pd.read_csv(
    AUDIT_FILE
)


usable = audit[
    (
        audit["has_TSK8"] == True
    )
    &
    (
        audit["preliminary_usable"]
        == True
    )
].copy()


print("=" * 70)
print("EXTRACCIÓN DE FEATURES TSK8")
print("=" * 70)

print(
    "\nParticipantes a procesar:",
    len(usable)
)


# ============================================================
# 10. MAPA PARTICIPANTE → ARCHIVO
# ============================================================

participants = pd.read_csv(
    PARTICIPANTS_FILE
)


participant_file_map = dict(
    zip(
        participants[
            "participant_id"
        ],

        participants[
            "merged_file"
        ]
    )
)


# ============================================================
# 11. EXTRAER FEATURES
# ============================================================

rows = []
errors = []


for _, row in tqdm(
    usable.iterrows(),
    total=len(usable),
    desc="Extrayendo características"
):

    participant_id = (
        row["participant_id"]
    )

    group = int(
        row["group"]
    )


    merged_filename = (
        participant_file_map.get(
            participant_id
        )
    )


    if merged_filename is None:

        errors.append({
            "participant_id":
                participant_id,

            "error":
                "merged_file no encontrado"
        })

        continue


    merged_path = (
        CLEAN_DATA
        /
        merged_filename
    )


    try:

        with open(
            merged_path,
            "r",
            encoding="utf-8"
        ) as f:

            payload = json.load(f)


        task_key, task = (
            find_tsk8(payload)
        )


        if task is None:

            raise ValueError(
                "TSK8 no encontrado"
            )


        features = (
            extract_features(task)
        )


        final_row = {

            "participant_id":
                participant_id,

            "group":
                group,

            **features
        }


        rows.append(
            final_row
        )


    except Exception as error:

        errors.append({

            "participant_id":
                participant_id,

            "error":
                str(error)
        })


# ============================================================
# 12. CREAR DATAFRAME
# ============================================================

features_df = pd.DataFrame(
    rows
)


# ============================================================
# 13. REVISAR INFINITOS
# ============================================================

numeric_cols = (
    features_df
    .select_dtypes(
        include=[np.number]
    )
    .columns
)


features_df[
    numeric_cols
] = features_df[
    numeric_cols
].replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 14. GUARDAR
# ============================================================

csv_path = (
    OUTPUT_DIR
    /
    "TSK8_features.csv"
)


excel_path = (
    OUTPUT_DIR
    /
    "TSK8_features.xlsx"
)


features_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


features_df.to_excel(
    excel_path,
    index=False
)


# ============================================================
# 15. REPORTE DE CALIDAD DE FEATURES
# ============================================================

feature_columns = [
    column
    for column
    in features_df.columns
    if column
    not in [
        "participant_id",
        "group"
    ]
]


quality_rows = []


for column in feature_columns:

    series = (
        features_df[column]
    )


    quality_rows.append({

        "feature":
            column,

        "missing_count":
            int(
                series.isna().sum()
            ),

        "missing_percent":
            float(
                series.isna().mean()
                * 100
            ),

        "unique_values":
            int(
                series.nunique(
                    dropna=True
                )
            ),

        "mean":
            series.mean(),

        "std":
            series.std(),

        "min":
            series.min(),

        "max":
            series.max()
    })


quality_df = pd.DataFrame(
    quality_rows
)


quality_path = (
    OUTPUT_DIR
    /
    "TSK8_feature_quality.csv"
)


quality_df.to_csv(
    quality_path,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 16. COLUMNAS CONSTANTES
# ============================================================

constant_features = quality_df[
    quality_df[
        "unique_values"
    ] <= 1
]


# ============================================================
# 17. RESULTADOS
# ============================================================

print("\n" + "=" * 70)
print("RESULTADOS")
print("=" * 70)


print(
    "\nFilas generadas:",
    len(features_df)
)


print(
    "Número de features:",
    len(feature_columns)
)


print(
    "\nDistribución de group:"
)

print(
    features_df[
        "group"
    ]
    .value_counts()
    .sort_index()
)


total_missing = int(
    features_df[
        feature_columns
    ]
    .isna()
    .sum()
    .sum()
)


print(
    "\nValores faltantes totales:",
    total_missing
)


print(
    "Features constantes:",
    len(constant_features)
)


if len(constant_features) > 0:

    print(
        constant_features[
            [
                "feature",
                "unique_values"
            ]
        ].to_string(
            index=False
        )
    )


if len(errors) > 0:

    errors_df = pd.DataFrame(
        errors
    )

    errors_df.to_csv(

        OUTPUT_DIR
        /
        "TSK8_feature_errors.csv",

        index=False,
        encoding="utf-8-sig"
    )


    print(
        "\nErrores encontrados:",
        len(errors)
    )


else:

    print(
        "\nErrores encontrados: 0"
    )


print(
    "\nArchivos generados:"
)

print(csv_path)
print(excel_path)
print(quality_path)


print(
    "\nEXTRACCIÓN FINALIZADA"
)