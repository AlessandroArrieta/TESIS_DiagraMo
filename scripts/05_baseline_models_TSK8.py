from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = (
    PROJECT_ROOT
    / "03_features"
    / "TSK8_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "06_models"
    / "TSK8"
    / "baseline"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CARGAR DATOS
# ============================================================

df = pd.read_csv(
    FEATURES_FILE
)


print("=" * 75)
print("BASELINE MACHINE LEARNING - TSK8")
print("=" * 75)

print(
    "\nDimensiones originales:",
    df.shape
)

print(
    "Participantes:",
    df["participant_id"].nunique()
)

print(
    "\nDistribución de clases:"
)

print(
    df["group"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 3. SEPARAR TARGET
# ============================================================

y = df["group"].astype(int)


X = df.drop(
    columns=[
        "participant_id",
        "group"
    ]
).copy()


print(
    "\nFeatures originales:",
    X.shape[1]
)


# ============================================================
# 4. ELIMINAR REDUNDANCIAS DETERMINÍSTICAS
# ============================================================

#
# Estas columnas son transformaciones matemáticas de:
#
# direction_circular_std
# azimuth_circular_std
#
# Por eso no aportan información independiente.
#

redundant_features = [

    "direction_resultant_length",
    "azimuth_resultant_length"

]


existing_redundant = [

    column
    for column in redundant_features
    if column in X.columns

]


X = X.drop(
    columns=existing_redundant
)


print(
    "Redundancias determinísticas eliminadas:",
    existing_redundant
)


# ============================================================
# 5. TRANSFORMAR VARIABLES ANGULARES
# ============================================================

#
# Los grados son circulares:
#
# 1° y 359° están muy cerca físicamente.
#
# Para ML usamos:
#
# sin(theta)
# cos(theta)
#

circular_features = [

    "direction_circular_mean_deg",
    "azimuth_circular_mean_deg"

]


for feature in circular_features:

    if feature not in X.columns:
        continue

    radians = np.deg2rad(
        X[feature]
    )

    base_name = feature.replace(
        "_circular_mean_deg",
        ""
    )

    X[
        f"{base_name}_mean_sin"
    ] = np.sin(
        radians
    )

    X[
        f"{base_name}_mean_cos"
    ] = np.cos(
        radians
    )

    X = X.drop(
        columns=[feature]
    )


print(
    "\nFeatures finales para modelado:",
    X.shape[1]
)


# ============================================================
# 6. CONTROL DE CALIDAD
# ============================================================

missing = int(
    X.isna()
    .sum()
    .sum()
)


infinite = int(
    np.isinf(
        X.select_dtypes(
            include=np.number
        )
    )
    .sum()
    .sum()
)


print(
    "\nValores faltantes en X:",
    missing
)

print(
    "Valores infinitos en X:",
    infinite
)


if missing > 0:
    raise ValueError(
        "Hay valores faltantes en las features."
    )


if infinite > 0:
    raise ValueError(
        "Hay valores infinitos en las features."
    )


# ============================================================
# 7. PESO PARA XGBOOST
# ============================================================

#
# class 0 = típico
# class 1 = dificultad
#

n_negative = int(
    (y == 0).sum()
)

n_positive = int(
    (y == 1).sum()
)


scale_pos_weight = (
    n_negative
    /
    n_positive
)


print(
    "\nscale_pos_weight XGBoost:",
    round(scale_pos_weight, 4)
)


# ============================================================
# 8. MODELOS
# ============================================================

#
# No hacemos tuning todavía.
#
# Son configuraciones baseline fijas.
#

models = {


    # --------------------------------------------------------
    # CONTROL
    # --------------------------------------------------------

    "Dummy": DummyClassifier(
        strategy="most_frequent"
    ),


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    "Random Forest": (
        RandomForestClassifier(

            n_estimators=300,

            class_weight="balanced",

            random_state=RANDOM_STATE,

            n_jobs=1
        )
    ),


    # --------------------------------------------------------
    # SVM
    # --------------------------------------------------------

    #
    # IMPORTANTE:
    #
    # StandardScaler está DENTRO del pipeline.
    #
    # En cada fold:
    #
    # scaler.fit(TRAIN)
    # scaler.transform(TRAIN)
    # scaler.transform(TEST)
    #
    # Esto evita data leakage.
    #

    "SVM RBF": Pipeline(
        steps=[

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                SVC(

                    kernel="rbf",

                    C=1.0,

                    gamma="scale",

                    class_weight="balanced",

                    probability=False,

                    random_state=RANDOM_STATE
                )
            )

        ]
    ),


    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    "XGBoost": (
        XGBClassifier(

            n_estimators=100,

            max_depth=6,

            learning_rate=0.3,

            subsample=1.0,

            colsample_bytree=1.0,

            scale_pos_weight=scale_pos_weight,

            eval_metric="logloss",

            random_state=RANDOM_STATE,

            n_jobs=1
        )
    ),


    # --------------------------------------------------------
    # LIGHTGBM
    # --------------------------------------------------------

    "LightGBM": (
        LGBMClassifier(

            n_estimators=100,

            class_weight="balanced",

            random_state=RANDOM_STATE,

            n_jobs=1,

            verbosity=-1
        )
    )

}


# ============================================================
# 9. VALIDACIÓN CRUZADA
# ============================================================

#
# 5 folds × 5 repeticiones
#
# Total:
# 25 evaluaciones por modelo
#

cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=5,

    random_state=RANDOM_STATE
)


print(
    "\nValidación:"
)

print(
    "Repeated Stratified 5-Fold CV"
)

print(
    "Repeticiones: 5"
)

print(
    "Total folds por modelo: 25"
)


# ============================================================
# 10. MÉTRICAS
# ============================================================

#
# Sensitivity:
# recall de class 1
#
# Specificity:
# recall de class 0
#

sensitivity_scorer = make_scorer(

    recall_score,

    pos_label=1,

    zero_division=0
)


specificity_scorer = make_scorer(

    recall_score,

    pos_label=0,

    zero_division=0
)


scoring = {

    "accuracy":
        "accuracy",

    "balanced_accuracy":
        "balanced_accuracy",

    "macro_f1":
        "f1_macro",

    "sensitivity":
        sensitivity_scorer,

    "specificity":
        specificity_scorer,

    "roc_auc":
        "roc_auc"

}


# ============================================================
# 11. EJECUTAR MODELOS
# ============================================================

summary_rows = []

fold_rows = []


for model_name, model in models.items():

    print(
        "\n" + "=" * 75
    )

    print(
        f"MODELO: {model_name}"
    )

    print(
        "=" * 75
    )


    results = cross_validate(

        estimator=model,

        X=X,

        y=y,

        cv=cv,

        scoring=scoring,

        n_jobs=-1,

        return_train_score=False
    )


    # --------------------------------------------------------
    # Guardar cada fold
    # --------------------------------------------------------

    n_folds = len(
        results[
            "test_balanced_accuracy"
        ]
    )


    for fold in range(
        n_folds
    ):

        fold_rows.append({

            "model":
                model_name,

            "fold":
                fold + 1,

            "accuracy":
                results[
                    "test_accuracy"
                ][fold],

            "balanced_accuracy":
                results[
                    "test_balanced_accuracy"
                ][fold],

            "macro_f1":
                results[
                    "test_macro_f1"
                ][fold],

            "sensitivity":
                results[
                    "test_sensitivity"
                ][fold],

            "specificity":
                results[
                    "test_specificity"
                ][fold],

            "roc_auc":
                results[
                    "test_roc_auc"
                ][fold]

        })


    # --------------------------------------------------------
    # Resumen
    # --------------------------------------------------------

    row = {
        "model":
            model_name
    }


    for metric in scoring.keys():

        values = results[
            f"test_{metric}"
        ]


        row[
            f"{metric}_mean"
        ] = float(
            np.mean(values)
        )


        row[
            f"{metric}_std"
        ] = float(
            np.std(
                values,
                ddof=1
            )
        )


    summary_rows.append(
        row
    )


    print(
        "\nBalanced Accuracy:"
    )

    print(
        f"{row['balanced_accuracy_mean']:.4f}"
        f" ± "
        f"{row['balanced_accuracy_std']:.4f}"
    )


    print(
        "Macro-F1:"
    )

    print(
        f"{row['macro_f1_mean']:.4f}"
        f" ± "
        f"{row['macro_f1_std']:.4f}"
    )


    print(
        "Sensitivity:"
    )

    print(
        f"{row['sensitivity_mean']:.4f}"
        f" ± "
        f"{row['sensitivity_std']:.4f}"
    )


    print(
        "Specificity:"
    )

    print(
        f"{row['specificity_mean']:.4f}"
        f" ± "
        f"{row['specificity_std']:.4f}"
    )


    print(
        "ROC-AUC:"
    )

    print(
        f"{row['roc_auc_mean']:.4f}"
        f" ± "
        f"{row['roc_auc_std']:.4f}"
    )


# ============================================================
# 12. DATAFRAMES
# ============================================================

summary_df = pd.DataFrame(
    summary_rows
)


folds_df = pd.DataFrame(
    fold_rows
)


# ============================================================
# 13. ORDENAR POR BALANCED ACCURACY
# ============================================================

summary_df = summary_df.sort_values(

    "balanced_accuracy_mean",

    ascending=False
).reset_index(
    drop=True
)


# ============================================================
# 14. GUARDAR RESULTADOS
# ============================================================

summary_path = (
    OUTPUT_DIR
    / "baseline_summary.csv"
)


folds_path = (
    OUTPUT_DIR
    / "baseline_folds.csv"
)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"
)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 15. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "baseline_results.xlsx"
)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    summary_df.to_excel(

        writer,

        sheet_name="Summary",

        index=False
    )


    folds_df.to_excel(

        writer,

        sheet_name="Folds",

        index=False
    )


# ============================================================
# 16. TABLA FORMATEADA PARA CONSOLA
# ============================================================

display_rows = []


for _, row in summary_df.iterrows():

    display_rows.append({

        "Model":
            row["model"],

        "Balanced Accuracy":
            (
                f"{row['balanced_accuracy_mean']:.3f}"
                f" ± "
                f"{row['balanced_accuracy_std']:.3f}"
            ),

        "Macro-F1":
            (
                f"{row['macro_f1_mean']:.3f}"
                f" ± "
                f"{row['macro_f1_std']:.3f}"
            ),

        "Sensitivity":
            (
                f"{row['sensitivity_mean']:.3f}"
                f" ± "
                f"{row['sensitivity_std']:.3f}"
            ),

        "Specificity":
            (
                f"{row['specificity_mean']:.3f}"
                f" ± "
                f"{row['specificity_std']:.3f}"
            ),

        "ROC-AUC":
            (
                f"{row['roc_auc_mean']:.3f}"
                f" ± "
                f"{row['roc_auc_std']:.3f}"
            )

    })


display_df = pd.DataFrame(
    display_rows
)


print(
    "\n\n"
    + "=" * 95
)

print(
    "RESUMEN FINAL"
)

print(
    "=" * 95
)


print(
    display_df.to_string(
        index=False
    )
)


# ============================================================
# 17. GRÁFICO BALANCED ACCURACY
# ============================================================

plot_df = summary_df[
    summary_df["model"] != "Dummy"
].copy()


plt.figure(
    figsize=(8, 5)
)


plt.bar(

    plot_df["model"],

    plot_df[
        "balanced_accuracy_mean"
    ],

    yerr=plot_df[
        "balanced_accuracy_std"
    ],

    capsize=5
)


plt.axhline(
    y=0.5,
    linestyle="--"
)


plt.ylabel(
    "Balanced Accuracy"
)


plt.title(
    "Baseline ML - TSK8"
)


plt.ylim(
    0,
    1
)


plt.xticks(
    rotation=20
)


plt.tight_layout()


plot_path = (
    OUTPUT_DIR
    / "baseline_balanced_accuracy.png"
)


plt.savefig(
    plot_path,
    dpi=300
)


plt.close()


# ============================================================
# 18. GUARDAR FEATURES UTILIZADAS
# ============================================================

features_used = pd.DataFrame({

    "feature":
        X.columns

})


features_used.to_csv(

    OUTPUT_DIR
    / "features_used_baseline.csv",

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 19. RESUMEN FINAL
# ============================================================

print(
    "\nFeatures utilizadas:",
    X.shape[1]
)


print(
    "Participantes:",
    len(X)
)


print(
    "\nArchivos generados:"
)

print(
    summary_path
)

print(
    folds_path
)

print(
    excel_path
)

print(
    plot_path
)


print(
    "\nBASELINE FINALIZADO"
)