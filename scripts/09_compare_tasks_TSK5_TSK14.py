from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42

TASK_NUMBERS = list(
    range(5, 15)
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_DIR = (
    PROJECT_ROOT
    / "03_features"
    / "all_tasks"
)

COMMON_FILE = (
    FEATURES_DIR
    / "common_cohort_TSK5_TSK14.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "06_models"
    / "task_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. XGBOOST CON BALANCE CALCULADO EN CADA FIT
# ============================================================

class AutoBalancedXGBClassifier(
    XGBClassifier
):

    def fit(
        self,
        X,
        y,
        **kwargs
    ):

        y_array = np.asarray(y)

        n_negative = np.sum(
            y_array == 0
        )

        n_positive = np.sum(
            y_array == 1
        )


        if n_positive > 0:

            weight = (
                n_negative
                /
                n_positive
            )

        else:

            weight = 1.0


        self.set_params(
            scale_pos_weight=weight
        )


        return super().fit(
            X,
            y,
            **kwargs
        )


# ============================================================
# 3. PREPARAR FEATURES
# ============================================================

def prepare_X(df):

    X = df.drop(
        columns=[
            "participant_id",
            "group"
        ]
    ).copy()


    # --------------------------------------------------------
    # Redundancias determinísticas
    # --------------------------------------------------------

    redundant = [

        "direction_resultant_length",
        "azimuth_resultant_length"

    ]


    X = X.drop(

        columns=[
            column
            for column
            in redundant
            if column in X.columns
        ]

    )


    # --------------------------------------------------------
    # Ángulos circulares → seno / coseno
    # --------------------------------------------------------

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


    return X


# ============================================================
# 4. MODELOS
# ============================================================

def build_models():

    models = {}


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    models[
        "Random Forest"
    ] = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "model",
            RandomForestClassifier(

                n_estimators=300,

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=1

            )
        )

    ])


    # --------------------------------------------------------
    # SVM
    # --------------------------------------------------------

    models[
        "SVM RBF"
    ] = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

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

    ])


    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    models[
        "XGBoost"
    ] = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "model",
            AutoBalancedXGBClassifier(

                n_estimators=100,

                max_depth=6,

                learning_rate=0.3,

                subsample=1.0,

                colsample_bytree=1.0,

                eval_metric="logloss",

                random_state=RANDOM_STATE,

                n_jobs=1,

                verbosity=0

            )
        )

    ])


    # --------------------------------------------------------
    # LIGHTGBM
    # --------------------------------------------------------

    models[
        "LightGBM"
    ] = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "model",
            LGBMClassifier(

                n_estimators=100,

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=1,

                verbosity=-1

            )
        )

    ])


    return models


# ============================================================
# 5. MÉTRICAS
# ============================================================

def calculate_metrics(
    estimator,
    X_test,
    y_test
):

    y_pred = estimator.predict(
        X_test
    )


    accuracy = accuracy_score(
        y_test,
        y_pred
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            y_pred
        )
    )


    macro_f1 = f1_score(

        y_test,
        y_pred,

        average="macro",

        zero_division=0

    )


    sensitivity = recall_score(

        y_test,
        y_pred,

        pos_label=1,

        zero_division=0

    )


    specificity = recall_score(

        y_test,
        y_pred,

        pos_label=0,

        zero_division=0

    )


    if hasattr(
        estimator,
        "predict_proba"
    ):

        y_score = (
            estimator
            .predict_proba(
                X_test
            )[:, 1]
        )


    elif hasattr(
        estimator,
        "decision_function"
    ):

        y_score = (
            estimator
            .decision_function(
                X_test
            )
        )


    else:

        y_score = y_pred


    auc = roc_auc_score(
        y_test,
        y_score
    )


    return {

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_f1":
            macro_f1,

        "sensitivity":
            sensitivity,

        "specificity":
            specificity,

        "roc_auc":
            auc

    }


# ============================================================
# 6. CARGAR COHORTE COMÚN
# ============================================================

common = pd.read_csv(
    COMMON_FILE
)


common = (
    common[
        [
            "participant_id",
            "group"
        ]
    ]
    .sort_values(
        "participant_id"
    )
    .reset_index(
        drop=True
    )
)


print("=" * 90)
print("COMPARACIÓN DE TAREAS TSK5–TSK14")
print("=" * 90)


print(
    "\nCohorte común:",
    len(common)
)


print(
    "\nDistribución common cohort:"
)


print(
    common[
        "group"
    ]
    .value_counts()
    .sort_index()
)


# ============================================================
# 7. CREAR FOLDS COMUNES
# ============================================================

#
# Los mismos índices serán utilizados
# para TODAS las tareas.
#

common_cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=3,

    random_state=RANDOM_STATE

)


common_splits = list(

    common_cv.split(

        common[
            "participant_id"
        ],

        common[
            "group"
        ]

    )

)


print(
    "\nValidación common cohort:"
)

print(
    "Repeated Stratified 5-Fold × 3"
)

print(
    "Total folds:",
    len(
        common_splits
    )
)


# ============================================================
# 8. RESULTADOS
# ============================================================

fold_rows = []


# ============================================================
# 9. FUNCIÓN DE EVALUACIÓN
# ============================================================

def evaluate_task(
    task_number,
    cohort_type,
    data,
    splits
):

    models = build_models()


    X = prepare_X(
        data
    )


    y = (
        data[
            "group"
        ]
        .astype(int)
        .reset_index(
            drop=True
        )
    )


    X = X.reset_index(
        drop=True
    )


    print(
        f"\nTSK{task_number}"
        f" | {cohort_type}"
        f" | N={len(data)}"
        f" | features={X.shape[1]}"
    )


    for model_name, model in models.items():


        ba_values = []


        for fold_number, (
            train_index,
            test_index

        ) in enumerate(
            splits,
            start=1
        ):


            X_train = X.iloc[
                train_index
            ]


            X_test = X.iloc[
                test_index
            ]


            y_train = y.iloc[
                train_index
            ]


            y_test = y.iloc[
                test_index
            ]


            model.fit(
                X_train,
                y_train
            )


            metrics = calculate_metrics(

                model,

                X_test,

                y_test

            )


            ba_values.append(
                metrics[
                    "balanced_accuracy"
                ]
            )


            fold_rows.append({

                "task_number":
                    task_number,

                "cohort":
                    cohort_type,

                "model":
                    model_name,

                "n":
                    len(data),

                "group0":
                    int(
                        (
                            y == 0
                        ).sum()
                    ),

                "group1":
                    int(
                        (
                            y == 1
                        ).sum()
                    ),

                "n_features":
                    X.shape[1],

                "fold":
                    fold_number,

                **metrics

            })


        print(

            f"  {model_name:<15}"
            f" BA="
            f"{np.mean(ba_values):.3f}"
            f" ± "
            f"{np.std(ba_values, ddof=1):.3f}"

        )


# ============================================================
# 10. RECORRER TAREAS
# ============================================================

for task_number in TASK_NUMBERS:


    task_path = (

        FEATURES_DIR
        /
        f"TSK{task_number}_features.csv"

    )


    task_df = pd.read_csv(
        task_path
    )


    task_df[
        "participant_id"
    ] = (
        task_df[
            "participant_id"
        ]
        .astype(str)
    )


    # ========================================================
    # A. AVAILABLE COHORT
    # ========================================================

    available = (
        task_df
        .sort_values(
            "participant_id"
        )
        .reset_index(
            drop=True
        )
    )


    available_cv = RepeatedStratifiedKFold(

        n_splits=5,

        n_repeats=3,

        random_state=RANDOM_STATE

    )


    available_splits = list(

        available_cv.split(

            available[
                "participant_id"
            ],

            available[
                "group"
            ]

        )

    )


    evaluate_task(

        task_number=task_number,

        cohort_type="AVAILABLE",

        data=available,

        splits=available_splits

    )


    # ========================================================
    # B. COMMON COHORT
    # ========================================================

    common_task = common.merge(

        task_df,

        on=[
            "participant_id",
            "group"
        ],

        how="left",

        validate="one_to_one"

    )


    #
    # No debería faltar ningún registro
    # porque common cohort exige que las
    # diez tareas sean utilizables.
    #

    if len(
        common_task
    ) != len(
        common
    ):

        raise ValueError(
            f"TSK{task_number}: "
            "cohorte común inconsistente."
        )


    evaluate_task(

        task_number=task_number,

        cohort_type="COMMON",

        data=common_task,

        splits=common_splits

    )


# ============================================================
# 11. DATAFRAME DE FOLDS
# ============================================================

folds_df = pd.DataFrame(
    fold_rows
)


folds_path = (

    OUTPUT_DIR
    /
    "task_comparison_folds.csv"

)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 12. RESUMEN
# ============================================================

metrics = [

    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "sensitivity",
    "specificity",
    "roc_auc"

]


summary_rows = []


for (
    task_number,
    cohort,
    model

), subset in folds_df.groupby(

    [
        "task_number",
        "cohort",
        "model"
    ]

):


    row = {

        "task_number":
            task_number,

        "cohort":
            cohort,

        "model":
            model,

        "n":
            subset[
                "n"
            ].iloc[0],

        "group0":
            subset[
                "group0"
            ].iloc[0],

        "group1":
            subset[
                "group1"
            ].iloc[0],

        "n_features":
            subset[
                "n_features"
            ].iloc[0],

        "n_folds":
            len(
                subset
            )

    }


    for metric in metrics:

        row[
            f"{metric}_mean"
        ] = subset[
            metric
        ].mean()


        row[
            f"{metric}_std"
        ] = subset[
            metric
        ].std(
            ddof=1
        )


    summary_rows.append(
        row
    )


summary_df = pd.DataFrame(
    summary_rows
)


summary_path = (

    OUTPUT_DIR
    /
    "task_comparison_summary.csv"

)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 13. MEJOR MODELO POR TAREA
# ============================================================

best_rows = []


for cohort_type in [
    "AVAILABLE",
    "COMMON"
]:


    cohort_summary = summary_df[

        summary_df[
            "cohort"
        ]
        ==
        cohort_type

    ]


    for task_number in TASK_NUMBERS:


        task_subset = cohort_summary[

            cohort_summary[
                "task_number"
            ]
            ==
            task_number

        ].sort_values(

            [
                "balanced_accuracy_mean",
                "roc_auc_mean"
            ],

            ascending=False

        )


        if len(
            task_subset
        ) == 0:

            continue


        best_rows.append(

            task_subset.iloc[0]
            .to_dict()

        )


best_df = pd.DataFrame(
    best_rows
)


best_path = (

    OUTPUT_DIR
    /
    "best_model_per_task.csv"

)


best_df.to_csv(

    best_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 14. RANKING COMMON
# ============================================================

common_best = best_df[

    best_df[
        "cohort"
    ]
    ==
    "COMMON"

].sort_values(

    [
        "balanced_accuracy_mean",
        "roc_auc_mean"
    ],

    ascending=False

).reset_index(
    drop=True
)


common_best.insert(

    0,

    "rank",

    range(
        1,
        len(
            common_best
        ) + 1
    )

)


ranking_path = (

    OUTPUT_DIR
    /
    "common_cohort_task_ranking.csv"

)


common_best.to_csv(

    ranking_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 15. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    /
    "task_comparison_results.xlsx"

)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    common_best.to_excel(

        writer,

        sheet_name="Common_Ranking",

        index=False

    )


    best_df.to_excel(

        writer,

        sheet_name="Best_Per_Task",

        index=False

    )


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
# 16. MOSTRAR RANKING COMMON
# ============================================================

print(
    "\n\n"
    + "=" * 120
)

print(
    "RANKING PRINCIPAL - COMMON COHORT"
)

print(
    "=" * 120
)


display_rows = []


for _, row in common_best.iterrows():


    display_rows.append({

        "Rank":
            int(
                row[
                    "rank"
                ]
            ),

        "Task":
            f"TSK{int(row['task_number'])}",

        "Model":
            row[
                "model"
            ],

        "N":
            int(
                row[
                    "n"
                ]
            ),

        "Accuracy":
            (
                f"{row['accuracy_mean']:.3f}"
                f" ± "
                f"{row['accuracy_std']:.3f}"
            ),

        "Balanced Accuracy":
            (
                f"{row['balanced_accuracy_mean']:.3f}"
                f" ± "
                f"{row['balanced_accuracy_std']:.3f}"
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
    display_df.to_string(
        index=False
    )
)


# ============================================================
# 17. GRÁFICO RANKING COMMON
# ============================================================

plot_df = (
    common_best
    .sort_values(
        "balanced_accuracy_mean",
        ascending=True
    )
)


labels = [

    f"TSK{int(row.task_number)}\n{row.model}"

    for row
    in plot_df.itertuples()

]


plt.figure(
    figsize=(10, 7)
)


plt.barh(

    labels,

    plot_df[
        "balanced_accuracy_mean"
    ],

    xerr=plot_df[
        "balanced_accuracy_std"
    ],

    capsize=4

)


plt.axvline(

    x=0.5,

    linestyle="--"

)


plt.xlabel(
    "Balanced Accuracy"
)


plt.title(
    "Comparación de tareas - Cohorte común"
)


plt.xlim(
    0,
    1
)


plt.tight_layout()


plot_path = (

    OUTPUT_DIR
    /
    "common_cohort_task_ranking.png"

)


plt.savefig(

    plot_path,

    dpi=300

)


plt.close()


# ============================================================
# 18. FINAL
# ============================================================

print(
    "\n"
    + "=" * 90
)

print(
    "COMPARACIÓN DE TAREAS FINALIZADA"
)

print(
    "=" * 90
)


print(
    "\nArchivos:"
)


print(
    ranking_path
)

print(
    best_path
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