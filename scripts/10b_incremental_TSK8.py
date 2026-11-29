from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    / "incremental_TSK8"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. COMPARACIONES
# ============================================================

COMPARISONS = {

    "C1":
        {
            "base": (9, 10),
            "plus_tsk8": (8, 9, 10)
        },

    "C2":
        {
            "base": (7, 9, 12),
            "plus_tsk8": (7, 8, 9, 12)
        },

    "C3":
        {
            "base": (7, 9, 10),
            "plus_tsk8": (7, 8, 9, 10)
        },

    "C4":
        {
            "base": (7, 9, 10, 12),
            "plus_tsk8": (7, 8, 9, 10, 12)
        }

}


ALL_TASKS = sorted(
    set(
        task
        for comparison in COMPARISONS.values()
        for combo in comparison.values()
        for task in combo
    )
)


# ============================================================
# 3. XGBOOST BALANCE AUTOMÁTICO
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
# 4. PREPARACIÓN DE FEATURES
# ============================================================

def prepare_task_features(
    df,
    task_number
):

    X = df.drop(
        columns=[
            "participant_id",
            "group"
        ]
    ).copy()


    # --------------------------------------------------------
    # REDUNDANCIAS DETERMINÍSTICAS
    # --------------------------------------------------------

    redundant = [
        "direction_resultant_length",
        "azimuth_resultant_length"
    ]


    X = X.drop(
        columns=[
            column
            for column in redundant
            if column in X.columns
        ]
    )


    # --------------------------------------------------------
    # VARIABLES CIRCULARES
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


    # --------------------------------------------------------
    # PREFIJO
    # --------------------------------------------------------

    X = X.add_prefix(
        f"TSK{task_number}__"
    )


    return X


# ============================================================
# 5. MODELOS
# ============================================================

def build_models():

    return {

        "Random Forest":

            Pipeline([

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

            ]),


        "SVM RBF":

            Pipeline([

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

            ]),


        "XGBoost":

            Pipeline([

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

            ]),


        "LightGBM":

            Pipeline([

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

    }


# ============================================================
# 6. MÉTRICAS
# ============================================================

def calculate_metrics(
    estimator,
    X_test,
    y_test
):

    y_pred = estimator.predict(
        X_test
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


    return {

        "accuracy":
            accuracy_score(
                y_test,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_test,
                y_pred
            ),

        "macro_f1":
            f1_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                y_test,
                y_pred,
                pos_label=1,
                zero_division=0
            ),

        "specificity":
            recall_score(
                y_test,
                y_pred,
                pos_label=0,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                y_test,
                y_score
            )

    }


# ============================================================
# 7. CARGAR COHORTE COMÚN
# ============================================================

common = pd.read_csv(
    COMMON_FILE
)


common[
    "participant_id"
] = (
    common[
        "participant_id"
    ]
    .astype(str)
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


y = (

    common[
        "group"
    ]
    .astype(int)
    .reset_index(
        drop=True
    )

)


print(
    "=" * 100
)

print(
    "APORTE INCREMENTAL DE TSK8"
)

print(
    "=" * 100
)


print(
    "\nCohorte común:",
    len(common)
)


print(
    "\nDistribución:"
)


print(
    y.value_counts()
    .sort_index()
)


# ============================================================
# 8. CARGAR FEATURES
# ============================================================

task_features = {}


for task_number in ALL_TASKS:


    path = (

        FEATURES_DIR
        /
        f"TSK{task_number}_features.csv"

    )


    df = pd.read_csv(
        path
    )


    df[
        "participant_id"
    ] = (
        df[
            "participant_id"
        ]
        .astype(str)
    )


    aligned = common.merge(

        df,

        on=[
            "participant_id",
            "group"
        ],

        how="left",

        validate="one_to_one"

    )


    if len(aligned) != len(common):

        raise ValueError(
            f"Problema alineando TSK{task_number}"
        )


    task_features[
        task_number
    ] = (

        prepare_task_features(
            aligned,
            task_number
        )

        .reset_index(
            drop=True
        )

    )


    print(
        f"TSK{task_number}: "
        f"{task_features[task_number].shape[1]} features"
    )


# ============================================================
# 9. CONSTRUIR COMBINACIÓN
# ============================================================

def build_combination(
    tasks
):

    return pd.concat(

        [
            task_features[
                task
            ]

            for task in tasks
        ],

        axis=1

    )


# ============================================================
# 10. FOLDS COMUNES
# ============================================================

cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=3,

    random_state=RANDOM_STATE

)


splits = list(

    cv.split(

        common[
            "participant_id"
        ],

        y

    )

)


print(
    "\nRepeated Stratified 5-Fold × 3"
)

print(
    "Total folds:",
    len(splits)
)


# ============================================================
# 11. EJECUCIÓN
# ============================================================

fold_rows = []


for comparison_id, config in COMPARISONS.items():


    base_tasks = config[
        "base"
    ]


    plus_tasks = config[
        "plus_tsk8"
    ]


    X_base = build_combination(
        base_tasks
    )


    X_plus = build_combination(
        plus_tasks
    )


    base_name = "+".join(
        f"TSK{x}"
        for x in base_tasks
    )


    plus_name = "+".join(
        f"TSK{x}"
        for x in plus_tasks
    )


    print(
        "\n"
        + "=" * 100
    )


    print(
        f"{comparison_id}"
    )


    print(
        f"BASE: {base_name}"
        f" ({X_base.shape[1]} features)"
    )


    print(
        f"+TSK8: {plus_name}"
        f" ({X_plus.shape[1]} features)"
    )


    print(
        "=" * 100
    )


    models = build_models()


    for model_name, model in models.items():


        for fold_number, (
            train_index,
            test_index

        ) in enumerate(
            splits,
            start=1
        ):


            y_train = y.iloc[
                train_index
            ]


            y_test = y.iloc[
                test_index
            ]


            # =================================================
            # BASE
            # =================================================

            X_train_base = X_base.iloc[
                train_index
            ]


            X_test_base = X_base.iloc[
                test_index
            ]


            model.fit(
                X_train_base,
                y_train
            )


            base_metrics = (
                calculate_metrics(

                    model,

                    X_test_base,

                    y_test

                )
            )


            # =================================================
            # + TSK8
            # =================================================

            X_train_plus = X_plus.iloc[
                train_index
            ]


            X_test_plus = X_plus.iloc[
                test_index
            ]


            model.fit(
                X_train_plus,
                y_train
            )


            plus_metrics = (
                calculate_metrics(

                    model,

                    X_test_plus,

                    y_test

                )
            )


            # =================================================
            # GUARDAR
            # =================================================

            fold_rows.append({

                "comparison":
                    comparison_id,

                "model":
                    model_name,

                "fold":
                    fold_number,

                "base_tasks":
                    base_name,

                "plus_tasks":
                    plus_name,

                "base_n_features":
                    X_base.shape[1],

                "plus_n_features":
                    X_plus.shape[1],


                "base_accuracy":
                    base_metrics[
                        "accuracy"
                    ],

                "plus_accuracy":
                    plus_metrics[
                        "accuracy"
                    ],

                "delta_accuracy":
                    (
                        plus_metrics[
                            "accuracy"
                        ]
                        -
                        base_metrics[
                            "accuracy"
                        ]
                    ),


                "base_balanced_accuracy":
                    base_metrics[
                        "balanced_accuracy"
                    ],

                "plus_balanced_accuracy":
                    plus_metrics[
                        "balanced_accuracy"
                    ],

                "delta_balanced_accuracy":
                    (
                        plus_metrics[
                            "balanced_accuracy"
                        ]
                        -
                        base_metrics[
                            "balanced_accuracy"
                        ]
                    ),


                "base_macro_f1":
                    base_metrics[
                        "macro_f1"
                    ],

                "plus_macro_f1":
                    plus_metrics[
                        "macro_f1"
                    ],


                "base_sensitivity":
                    base_metrics[
                        "sensitivity"
                    ],

                "plus_sensitivity":
                    plus_metrics[
                        "sensitivity"
                    ],


                "base_specificity":
                    base_metrics[
                        "specificity"
                    ],

                "plus_specificity":
                    plus_metrics[
                        "specificity"
                    ],


                "base_roc_auc":
                    base_metrics[
                        "roc_auc"
                    ],

                "plus_roc_auc":
                    plus_metrics[
                        "roc_auc"
                    ],

                "delta_roc_auc":
                    (
                        plus_metrics[
                            "roc_auc"
                        ]
                        -
                        base_metrics[
                            "roc_auc"
                        ]
                    )

            })


# ============================================================
# 12. DATAFRAME FOLDS
# ============================================================

folds_df = pd.DataFrame(
    fold_rows
)


folds_path = (

    OUTPUT_DIR
    / "incremental_TSK8_folds.csv"

)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 13. RESUMEN
# ============================================================

summary_rows = []


for (
    comparison,
    model

), subset in folds_df.groupby(

    [
        "comparison",
        "model"
    ]

):


    delta_ba = subset[
        "delta_balanced_accuracy"
    ]


    delta_acc = subset[
        "delta_accuracy"
    ]


    delta_auc = subset[
        "delta_roc_auc"
    ]


    summary_rows.append({

        "comparison":
            comparison,

        "model":
            model,

        "base_tasks":
            subset[
                "base_tasks"
            ].iloc[0],

        "plus_tasks":
            subset[
                "plus_tasks"
            ].iloc[0],

        "base_features":
            int(
                subset[
                    "base_n_features"
                ].iloc[0]
            ),

        "plus_features":
            int(
                subset[
                    "plus_n_features"
                ].iloc[0]
            ),


        # ----------------------------------------------
        # ACCURACY
        # ----------------------------------------------

        "base_accuracy_mean":
            subset[
                "base_accuracy"
            ].mean(),

        "plus_accuracy_mean":
            subset[
                "plus_accuracy"
            ].mean(),

        "delta_accuracy_mean":
            delta_acc.mean(),

        "delta_accuracy_median":
            delta_acc.median(),


        # ----------------------------------------------
        # BALANCED ACCURACY
        # ----------------------------------------------

        "base_ba_mean":
            subset[
                "base_balanced_accuracy"
            ].mean(),

        "plus_ba_mean":
            subset[
                "plus_balanced_accuracy"
            ].mean(),

        "delta_ba_mean":
            delta_ba.mean(),

        "delta_ba_median":
            delta_ba.median(),

        "ba_improved_folds":
            int(
                (
                    delta_ba > 0
                ).sum()
            ),

        "ba_equal_folds":
            int(
                (
                    delta_ba == 0
                ).sum()
            ),

        "ba_worse_folds":
            int(
                (
                    delta_ba < 0
                ).sum()
            ),


        # ----------------------------------------------
        # SENSIBILIDAD / ESPECIFICIDAD
        # ----------------------------------------------

        "base_sensitivity":
            subset[
                "base_sensitivity"
            ].mean(),

        "plus_sensitivity":
            subset[
                "plus_sensitivity"
            ].mean(),

        "base_specificity":
            subset[
                "base_specificity"
            ].mean(),

        "plus_specificity":
            subset[
                "plus_specificity"
            ].mean(),


        # ----------------------------------------------
        # ROC-AUC
        # ----------------------------------------------

        "base_auc_mean":
            subset[
                "base_roc_auc"
            ].mean(),

        "plus_auc_mean":
            subset[
                "plus_roc_auc"
            ].mean(),

        "delta_auc_mean":
            delta_auc.mean(),

        "auc_improved_folds":
            int(
                (
                    delta_auc > 0
                ).sum()
            ),

        "auc_equal_folds":
            int(
                (
                    delta_auc == 0
                ).sum()
            ),

        "auc_worse_folds":
            int(
                (
                    delta_auc < 0
                ).sum()
            )

    })


summary_df = pd.DataFrame(
    summary_rows
)


summary_df = summary_df.sort_values(

    [
        "delta_ba_mean",
        "delta_accuracy_mean",
        "delta_auc_mean"
    ],

    ascending=False

).reset_index(
    drop=True
)


summary_path = (

    OUTPUT_DIR
    / "incremental_TSK8_summary.csv"

)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 14. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "incremental_TSK8_results.xlsx"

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
# 15. MOSTRAR RESULTADOS
# ============================================================

print(
    "\n\n"
    + "=" * 130
)

print(
    "RESULTADOS: APORTE INCREMENTAL DE TSK8"
)

print(
    "=" * 130
)


display_rows = []


for _, row in summary_df.iterrows():


    display_rows.append({

        "Comparison":
            row[
                "comparison"
            ],

        "Model":
            row[
                "model"
            ],

        "Base":
            row[
                "base_tasks"
            ],

        "+TSK8":
            row[
                "plus_tasks"
            ],

        "Acc Base":
            f"{row['base_accuracy_mean']:.3f}",

        "Acc +8":
            f"{row['plus_accuracy_mean']:.3f}",

        "Δ Acc":
            f"{row['delta_accuracy_mean']:+.3f}",

        "BA Base":
            f"{row['base_ba_mean']:.3f}",

        "BA +8":
            f"{row['plus_ba_mean']:.3f}",

        "Δ BA":
            f"{row['delta_ba_mean']:+.3f}",

        "BA improved":
            (
                f"{int(row['ba_improved_folds'])}/15"
            ),

        "Sensitivity":
            (
                f"{row['base_sensitivity']:.3f}"
                f"→"
                f"{row['plus_sensitivity']:.3f}"
            ),

        "Specificity":
            (
                f"{row['base_specificity']:.3f}"
                f"→"
                f"{row['plus_specificity']:.3f}"
            ),

        "AUC":
            (
                f"{row['base_auc_mean']:.3f}"
                f"→"
                f"{row['plus_auc_mean']:.3f}"
            ),

        "Δ AUC":
            f"{row['delta_auc_mean']:+.3f}"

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
# 16. RESUMEN SOLO XGBOOST
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "XGBOOST - EFECTO DE AGREGAR TSK8"
)

print(
    "=" * 110
)


xgb_df = summary_df[

    summary_df[
        "model"
    ]
    ==
    "XGBoost"

].copy()


for _, row in xgb_df.iterrows():


    print(
        f"\n{row['base_tasks']}"
        f" -> "
        f"{row['plus_tasks']}"
    )


    print(
        f"  Accuracy: "
        f"{row['base_accuracy_mean']:.3f}"
        f" -> "
        f"{row['plus_accuracy_mean']:.3f}"
        f" "
        f"({row['delta_accuracy_mean']:+.3f})"
    )


    print(
        f"  Balanced Accuracy: "
        f"{row['base_ba_mean']:.3f}"
        f" -> "
        f"{row['plus_ba_mean']:.3f}"
        f" "
        f"({row['delta_ba_mean']:+.3f})"
    )


    print(
        f"  BA mejoró en "
        f"{int(row['ba_improved_folds'])}/15 folds"
    )


    print(
        f"  ROC-AUC: "
        f"{row['base_auc_mean']:.3f}"
        f" -> "
        f"{row['plus_auc_mean']:.3f}"
        f" "
        f"({row['delta_auc_mean']:+.3f})"
    )


# ============================================================
# 17. GRÁFICO XGBOOST
# ============================================================

if not xgb_df.empty:


    plot_df = (
        xgb_df
        .sort_values(
            "delta_ba_mean"
        )
    )


    labels = (

        plot_df[
            "base_tasks"
        ]

        +
        "\n+ TSK8"

    )


    plt.figure(
        figsize=(10, 6)
    )


    plt.barh(

        labels,

        plot_df[
            "delta_ba_mean"
        ]

    )


    plt.axvline(
        x=0,
        linestyle="--"
    )


    plt.xlabel(
        "Cambio en Balanced Accuracy"
    )


    plt.title(
        "Aporte incremental de TSK8 - XGBoost"
    )


    plt.tight_layout()


    plot_path = (

        OUTPUT_DIR
        / "incremental_TSK8_XGBoost.png"

    )


    plt.savefig(
        plot_path,
        dpi=300
    )


    plt.close()


else:

    plot_path = None


# ============================================================
# 18. FINAL
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "ANÁLISIS INCREMENTAL FINALIZADO"
)

print(
    "=" * 100
)


print(
    "\nArchivos:"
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


if plot_path is not None:

    print(
        plot_path
    )