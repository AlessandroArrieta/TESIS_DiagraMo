from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    mannwhitneyu,
    spearmanr,
    chi2_contingency
)


# ============================================================
# 1. RUTAS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = (
    PROJECT_ROOT
    / "03_features"
    / "TSK8_features.csv"
)

PARTICIPANTS_FILE = (
    PROJECT_ROOT
    / "01_inventory"
    / "participants_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "05_eda"
    / "TSK8"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOTS_DIR = OUTPUT_DIR / "plots"

PLOTS_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# 2. CARGAR DATOS
# ============================================================

df = pd.read_csv(
    FEATURES_FILE
)

participants = pd.read_csv(
    PARTICIPANTS_FILE
)


# Variables demográficas necesarias
demographic_cols = [
    "participant_id",
    "age",
    "sex_female",
    "class"
]


participants_demo = participants[
    demographic_cols
].copy()


df = df.merge(
    participants_demo,
    on="participant_id",
    how="left"
)


print("=" * 75)
print("EDA - TSK8 UPPER LOOPS FAST")
print("=" * 75)


# ============================================================
# 3. VALIDACIONES BÁSICAS
# ============================================================

print("\nDimensiones:")
print(df.shape)

print(
    "\nParticipantes duplicados:",
    df["participant_id"].duplicated().sum()
)

print(
    "Valores nulos:",
    df.isna().sum().sum()
)


numeric_columns = (
    df
    .select_dtypes(include=np.number)
    .columns
)

number_infinite = np.isinf(
    df[numeric_columns]
).sum().sum()

print(
    "Valores infinitos:",
    number_infinite
)


print("\nDistribución de clases:")

print(
    df["group"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 4. DISTRIBUCIÓN DE CLASES
# ============================================================

class_counts = (
    df["group"]
    .value_counts()
    .sort_index()
)


plt.figure(
    figsize=(6, 5)
)

plt.bar(
    ["Típico (0)", "Dificultad (1)"],
    class_counts.values
)

plt.ylabel(
    "Número de participantes"
)

plt.title(
    "Distribución de clases - TSK8"
)

for i, value in enumerate(
    class_counts.values
):
    plt.text(
        i,
        value + 2,
        str(value),
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    PLOTS_DIR
    / "01_class_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 5. RESUMEN DEMOGRÁFICO
# ============================================================

demo_rows = []

for group in [0, 1]:

    subset = df[
        df["group"] == group
    ]

    demo_rows.append({

        "group":
            group,

        "n":
            len(subset),

        "age_mean":
            subset["age"].mean(),

        "age_std":
            subset["age"].std(),

        "age_median":
            subset["age"].median(),

        "female_n":
            int(
                subset["sex_female"]
                .sum()
            ),

        "female_percent":
            subset["sex_female"]
            .mean()
            * 100,

        "class_mean":
            subset["class"].mean(),

        "class_median":
            subset["class"].median()
    })


demographic_summary = pd.DataFrame(
    demo_rows
)


demographic_summary.to_csv(
    OUTPUT_DIR
    / "demographic_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\nResumen demográfico:")

print(
    demographic_summary
    .to_string(index=False)
)


# ============================================================
# 6. TESTS PARA CONFOUNDERS
# ============================================================

group0 = df[
    df["group"] == 0
]

group1 = df[
    df["group"] == 1
]


# Edad
age_group0 = group0["age"].dropna()
age_group1 = group1["age"].dropna()

u_age, p_age = mannwhitneyu(
    age_group0,
    age_group1,
    alternative="two-sided"
)


# Grado
class_group0 = group0["class"].dropna()
class_group1 = group1["class"].dropna()

u_class, p_class = mannwhitneyu(
    class_group0,
    class_group1,
    alternative="two-sided"
)


# Sexo
sex_table = pd.crosstab(
    df["group"],
    df["sex_female"]
)


chi2, p_sex, _, _ = (
    chi2_contingency(
        sex_table
    )
)


confounders = pd.DataFrame({

    "variable": [
        "age",
        "class",
        "sex_female"
    ],

    "test": [
        "Mann-Whitney U",
        "Mann-Whitney U",
        "Chi-square"
    ],

    "p_value": [
        p_age,
        p_class,
        p_sex
    ]
})


confounders.to_csv(
    OUTPUT_DIR
    / "confounder_tests.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\nPosibles confounders:")

print(
    confounders.to_string(
        index=False
    )
)


# ============================================================
# 7. FEATURES
# ============================================================

excluded_columns = [

    "participant_id",
    "group",

    # demográficas
    "age",
    "sex_female",
    "class"
]


feature_columns = [

    column

    for column in df.columns

    if column
    not in excluded_columns
]


print(
    "\nNúmero de features originales:",
    len(feature_columns)
)


# ============================================================
# 8. FEATURES CIRCULARES QUE NO DEBEMOS TESTEAR
#    COMO VARIABLES LINEALES
# ============================================================

circular_mean_features = [

    "direction_circular_mean_deg",
    "azimuth_circular_mean_deg"

]


test_features = [

    feature

    for feature in feature_columns

    if feature
    not in circular_mean_features

]


# ============================================================
# 9. BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(pvalues):

    pvalues = np.asarray(
        pvalues,
        dtype=float
    )

    n = len(pvalues)

    order = np.argsort(
        pvalues
    )

    ranked = pvalues[
        order
    ]

    adjusted = (
        ranked
        *
        n
        /
        np.arange(
            1,
            n + 1
        )
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.minimum(
        adjusted,
        1
    )

    result = np.empty(
        n
    )

    result[
        order
    ] = adjusted

    return result


# ============================================================
# 10. COMPARACIÓN UNIVARIADA ENTRE GRUPOS
# ============================================================

comparison_rows = []


for feature in test_features:

    x0 = (
        group0[feature]
        .dropna()
        .values
    )

    x1 = (
        group1[feature]
        .dropna()
        .values
    )


    U, p = mannwhitneyu(
        x0,
        x1,
        alternative="two-sided"
    )


    # Rank-biserial correlation
    # positiva => valores mayores en group=1
    rank_biserial = (
        1
        -
        (
            2 * U
            /
            (len(x0) * len(x1))
        )
    )


    comparison_rows.append({

        "feature":
            feature,

        "group0_mean":
            np.mean(x0),

        "group1_mean":
            np.mean(x1),

        "group0_median":
            np.median(x0),

        "group1_median":
            np.median(x1),

        "rank_biserial":
            rank_biserial,

        "abs_effect":
            abs(rank_biserial),

        "p_value":
            p

    })


comparison = pd.DataFrame(
    comparison_rows
)


comparison[
    "p_fdr"
] = benjamini_hochberg(
    comparison["p_value"]
)


comparison[
    "significant_fdr_005"
] = (
    comparison["p_fdr"]
    < 0.05
)


comparison = comparison.sort_values(
    "abs_effect",
    ascending=False
)


comparison.to_csv(
    OUTPUT_DIR
    / "feature_group_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


print(
    "\nTop 15 diferencias exploratorias:"
)

print(

    comparison[
        [
            "feature",
            "group0_median",
            "group1_median",
            "rank_biserial",
            "p_value",
            "p_fdr"
        ]
    ]
    .head(15)
    .to_string(
        index=False
    )

)


print(
    "\nFeatures significativas después de FDR:",
    comparison[
        "significant_fdr_005"
    ].sum()
)


# ============================================================
# 11. CORRELACIONES
# ============================================================

#
# Las medias angulares se excluyen porque una
# correlación lineal/rank común no respeta su naturaleza circular.
#

correlation_features = [

    feature

    for feature in feature_columns

    if feature
    not in circular_mean_features

]


corr_matrix = (
    df[
        correlation_features
    ]
    .corr(
        method="spearman"
    )
)


correlation_rows = []


for i in range(
    len(correlation_features)
):

    for j in range(
        i + 1,
        len(correlation_features)
    ):

        feature_a = (
            correlation_features[i]
        )

        feature_b = (
            correlation_features[j]
        )

        rho = corr_matrix.loc[
            feature_a,
            feature_b
        ]


        if abs(rho) >= 0.90:

            correlation_rows.append({

                "feature_1":
                    feature_a,

                "feature_2":
                    feature_b,

                "spearman_rho":
                    rho,

                "abs_rho":
                    abs(rho)

            })


high_correlations = pd.DataFrame(
    correlation_rows
)


if not high_correlations.empty:

    high_correlations = (
        high_correlations
        .sort_values(
            "abs_rho",
            ascending=False
        )
    )


high_correlations.to_csv(
    OUTPUT_DIR
    / "high_correlations.csv",
    index=False,
    encoding="utf-8-sig"
)


print(
    "\nPares con |Spearman rho| >= 0.90:",
    len(high_correlations)
)


if len(high_correlations) > 0:

    print(

        high_correlations[
            [
                "feature_1",
                "feature_2",
                "spearman_rho"
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )

    )


# ============================================================
# 12. DETECCIÓN EXPLORATORIA DE OUTLIERS
# ============================================================

#
# NO se eliminan.
# Solo los contamos.
#

outlier_rows = []


for feature in feature_columns:

    x = df[
        feature
    ].values


    q1 = np.percentile(
        x,
        25
    )

    q3 = np.percentile(
        x,
        75
    )

    value_iqr = (
        q3 - q1
    )


    lower = (
        q1
        -
        1.5 * value_iqr
    )

    upper = (
        q3
        +
        1.5 * value_iqr
    )


    n_outliers = int(
        (
            (x < lower)
            |
            (x > upper)
        ).sum()
    )


    outlier_rows.append({

        "feature":
            feature,

        "q1":
            q1,

        "q3":
            q3,

        "iqr":
            value_iqr,

        "lower_bound":
            lower,

        "upper_bound":
            upper,

        "outlier_count":
            n_outliers,

        "outlier_percent":
            (
                n_outliers
                /
                len(df)
                *
                100
            ),

        "minimum":
            np.min(x),

        "maximum":
            np.max(x)

    })


outliers = pd.DataFrame(
    outlier_rows
).sort_values(
    "outlier_count",
    ascending=False
)


outliers.to_csv(
    OUTPUT_DIR
    / "outlier_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


print(
    "\nFeatures con más valores extremos:"
)

print(

    outliers[
        [
            "feature",
            "outlier_count",
            "outlier_percent",
            "minimum",
            "maximum"
        ]
    ]
    .head(15)
    .to_string(
        index=False
    )

)


# ============================================================
# 13. FEATURES MATEMÁTICAMENTE REDUNDANTES
# ============================================================

redundant_features = pd.DataFrame({

    "keep": [
        "direction_circular_std",
        "azimuth_circular_std"
    ],

    "remove_for_modeling": [
        "direction_resultant_length",
        "azimuth_resultant_length"
    ],

    "reason": [
        "Deterministic transformation of circular dispersion",
        "Deterministic transformation of circular dispersion"
    ]

})


redundant_features.to_csv(
    OUTPUT_DIR
    / "deterministic_redundancies.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 14. BOXPLOTS DE LAS FEATURES CON MAYOR EFECTO
# ============================================================

top_features = (

    comparison[
        "feature"
    ]
    .head(10)
    .tolist()

)


for index, feature in enumerate(
    top_features,
    start=1
):

    plt.figure(
        figsize=(6, 5)
    )

    plt.boxplot(
    [
        group0[feature].values,
        group1[feature].values
    ],
    tick_labels=[
        "Típico (0)",
        "Dificultad (1)"
    ],
    showfliers=True
)

    plt.ylabel(
        feature
    )

    plt.title(
        f"{feature} por grupo"
    )

    plt.tight_layout()

    plt.savefig(

        PLOTS_DIR
        /
        f"{index + 1:02d}_{feature}.png",

        dpi=300
    )

    plt.close()


# ============================================================
# 15. CORRELATION HEATMAP - TOP 15
# ============================================================

top_15 = (

    comparison[
        "feature"
    ]
    .head(15)
    .tolist()

)


top_corr = (
    df[top_15]
    .corr(
        method="spearman"
    )
)


plt.figure(
    figsize=(12, 10)
)

plt.imshow(
    top_corr,
    aspect="auto"
)

plt.colorbar(
    label="Spearman rho"
)

plt.xticks(
    range(len(top_15)),
    top_15,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(top_15)),
    top_15,
    fontsize=8
)

plt.title(
    "Correlación entre las 15 features con mayor efecto"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR
    / "12_top15_correlation.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. GUARDAR DATA COMPLETA CON DEMOGRAFÍA
# ============================================================

df.to_csv(
    OUTPUT_DIR
    / "TSK8_features_with_demographics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 17. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 75)

print(
    "EDA FINALIZADO"
)

print("=" * 75)

print(
    "\nArchivos guardados en:"
)

print(
    OUTPUT_DIR
)

print(
    "\nNO se eliminó ningún outlier."
)

print(
    "NO se escalaron las variables."
)

print(
    "NO se realizó selección de variables para ML."
)

print(
    "NO se utilizó el target para transformar los datos."
)