from pathlib import Path
from itertools import combinations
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

SELECTED_TASKS = [
    7,
    9,
    10,
    12
]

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
    / "multitask_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. XGBOOST CON BALANCE AUTOMÁTICO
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
# 3. PREPARAR FEATURES DE UNA TAREA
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
    # REDUNDANCIAS MATEMÁTICAS
    # --------------------------------------------------------

    redundant_features = [

        "direction_resultant_length",
        "azimuth_resultant_length"

    ]


    X = X.drop(

        columns=[
            feature
            for feature
            in redundant_features
            if feature in X.columns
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
    # PREFIJO DE TAREA
    # --------------------------------------------------------

    X = X.add_prefix(
        f"TSK{task_number}__"
    )


    return X


# ============================================================
# 4. MODELOS BASELINE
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


    roc_auc = roc_auc_score(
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
            roc_auc

    }


# ============================================================
# 6. CARGAR COHORTE COMÚN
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


print("=" * 100)
print("COMPARACIÓN DE COMBINACIONES MULTITAREA")
print("=" * 100)


print(
    "\nCohorte común:",
    len(common)
)


print(
    "\nDistribución:"
)


print(

    common[
        "group"
    ]
    .value_counts()
    .sort_index()

)


# ============================================================
# 7. CARGAR FEATURES DE LAS 4 TAREAS
# ============================================================

task_features = {}


for task_number in SELECTED_TASKS:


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


    if len(
        aligned
    ) != len(
        common
    ):

        raise ValueError(
            f"Problema alineando TSK{task_number}"
        )


    X_task = prepare_task_features(

        aligned,

        task_number

    )


    task_features[
        task_number
    ] = (
        X_task.reset_index(
            drop=True
        )
    )


    print(

        f"TSK{task_number}: "
        f"{X_task.shape[1]} features"

    )


# ============================================================
# 8. GENERAR TODAS LAS COMBINACIONES
# ============================================================

task_combinations = []


for size in range(
    1,
    len(
        SELECTED_TASKS
    ) + 1
):


    for combo in combinations(
        SELECTED_TASKS,
        size
    ):

        task_combinations.append(
            combo
        )


print(
    "\nTotal de representaciones:",
    len(
        task_combinations
    )
)


for combo in task_combinations:

    print(
        " + ".join(
            f"TSK{x}"
            for x in combo
        )
    )


# ============================================================
# 9. TARGET
# ============================================================

y = (

    common[
        "group"
    ]
    .astype(int)
    .reset_index(
        drop=True
    )

)


# ============================================================
# 10. LOS MISMOS FOLDS PARA TODAS LAS COMBINACIONES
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
# 11. ENTRENAMIENTO
# ============================================================

fold_rows = []


for combo in task_combinations:


    combination_name = "+".join(

        f"TSK{x}"

        for x in combo

    )


    # --------------------------------------------------------
    # CONCATENAR FEATURES
    # --------------------------------------------------------

    X = pd.concat(

        [
            task_features[
                task_number
            ]

            for task_number
            in combo
        ],

        axis=1

    )


    print(
        "\n"
        + "=" * 90
    )

    print(

        f"{combination_name}"
        f" | tareas={len(combo)}"
        f" | features={X.shape[1]}"

    )

    print(
        "=" * 90
    )


    models = build_models()


    for (
        model_name,
        model

    ) in models.items():


        fold_ba = []
        fold_acc = []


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


            fold_ba.append(
                metrics[
                    "balanced_accuracy"
                ]
            )


            fold_acc.append(
                metrics[
                    "accuracy"
                ]
            )


            fold_rows.append({

                "combination":
                    combination_name,

                "tasks":
                    "|".join(
                        str(x)
                        for x in combo
                    ),

                "n_tasks":
                    len(combo),

                "n_features":
                    X.shape[1],

                "model":
                    model_name,

                "fold":
                    fold_number,

                **metrics

            })


        print(

            f"{model_name:<15}"
            f" Acc="
            f"{np.mean(fold_acc):.3f}"
            f" | BA="
            f"{np.mean(fold_ba):.3f}"
            f" ± "
            f"{np.std(fold_ba, ddof=1):.3f}"

        )


# ============================================================
# 12. FOLD DATAFRAME
# ============================================================

folds_df = pd.DataFrame(
    fold_rows
)


folds_path = (

    OUTPUT_DIR
    / "multitask_folds.csv"

)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 13. RESUMEN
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
    combination,
    model

), subset in folds_df.groupby(

    [
        "combination",
        "model"
    ]

):


    row = {

        "combination":
            combination,

        "tasks":
            subset[
                "tasks"
            ].iloc[0],

        "n_tasks":
            int(
                subset[
                    "n_tasks"
                ].iloc[0]
            ),

        "n_features":
            int(
                subset[
                    "n_features"
                ].iloc[0]
            ),

        "model":
            model,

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


# ============================================================
# 14. MEJOR SINGLE POR MODELO
# ============================================================

single_df = summary_df[

    summary_df[
        "n_tasks"
    ]
    ==
    1

].copy()


best_single_by_model = {}


for model_name in single_df[
    "model"
].unique():


    subset = single_df[

        single_df[
            "model"
        ]
        ==
        model_name

    ].sort_values(

        "balanced_accuracy_mean",

        ascending=False

    )


    best_single_by_model[
        model_name
    ] = subset.iloc[0]


# ============================================================
# 15. GANANCIA VS MEJOR TAREA INDIVIDUAL
# ============================================================

gain_rows = []


for _, row in summary_df.iterrows():


    baseline = best_single_by_model[
        row[
            "model"
        ]
    ]


    gain_rows.append({

        **row.to_dict(),

        "best_single_reference":
            baseline[
                "combination"
            ],

        "best_single_ba":
            baseline[
                "balanced_accuracy_mean"
            ],

        "gain_ba_vs_best_single":
            (
                row[
                    "balanced_accuracy_mean"
                ]
                -
                baseline[
                    "balanced_accuracy_mean"
                ]
            ),

        "best_single_accuracy":
            baseline[
                "accuracy_mean"
            ],

        "gain_accuracy_vs_best_single":
            (
                row[
                    "accuracy_mean"
                ]
                -
                baseline[
                    "accuracy_mean"
                ]
            )

    })


gain_df = pd.DataFrame(
    gain_rows
)


# ============================================================
# 16. SOLO MULTITAREA
# ============================================================

multitask_df = gain_df[

    gain_df[
        "n_tasks"
    ]
    >
    1

].copy()


multitask_ranking = (

    multitask_df

    .sort_values(

        [
            "balanced_accuracy_mean",
            "accuracy_mean",
            "roc_auc_mean"
        ],

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


multitask_ranking.insert(

    0,

    "rank",

    range(
        1,
        len(
            multitask_ranking
        ) + 1
    )

)


# ============================================================
# 17. MEJOR MODELO POR COMBINACIÓN
# ============================================================

best_per_combination_rows = []


for combination in summary_df[
    "combination"
].unique():


    subset = summary_df[

        summary_df[
            "combination"
        ]
        ==
        combination

    ].sort_values(

        [
            "balanced_accuracy_mean",
            "accuracy_mean",
            "roc_auc_mean"
        ],

        ascending=False

    )


    best_per_combination_rows.append(

        subset.iloc[0]
        .to_dict()

    )


best_per_combination_df = (

    pd.DataFrame(
        best_per_combination_rows
    )

    .sort_values(

        "balanced_accuracy_mean",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


# ============================================================
# 18. GUARDAR
# ============================================================

summary_path = (

    OUTPUT_DIR
    / "multitask_summary.csv"

)


gain_path = (

    OUTPUT_DIR
    / "multitask_gain_vs_single.csv"

)


ranking_path = (

    OUTPUT_DIR
    / "multitask_ranking.csv"

)


best_combo_path = (

    OUTPUT_DIR
    / "best_model_per_combination.csv"

)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)


gain_df.to_csv(

    gain_path,

    index=False,

    encoding="utf-8-sig"

)


multitask_ranking.to_csv(

    ranking_path,

    index=False,

    encoding="utf-8-sig"

)


best_per_combination_df.to_csv(

    best_combo_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 19. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "multitask_comparison_results.xlsx"

)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    multitask_ranking.to_excel(

        writer,

        sheet_name="Multitask_Ranking",

        index=False

    )


    best_per_combination_df.to_excel(

        writer,

        sheet_name="Best_Per_Combination",

        index=False

    )


    gain_df.to_excel(

        writer,

        sheet_name="Gain_vs_Single",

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
# 20. MOSTRAR MEJORES MULTITAREA
# ============================================================

print(
    "\n\n"
    + "=" * 125
)

print(
    "TOP MULTITAREA"
)

print(
    "=" * 125
)


top_multitask = multitask_ranking.head(
    15
)


display_rows = []


for _, row in top_multitask.iterrows():


    display_rows.append({

        "Rank":
            int(
                row[
                    "rank"
                ]
            ),

        "Combination":
            row[
                "combination"
            ],

        "Model":
            row[
                "model"
            ],

        "Features":
            int(
                row[
                    "n_features"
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
            ),

        "Δ BA":
            f"{row['gain_ba_vs_best_single']:+.3f}",

        "Δ Accuracy":
            f"{row['gain_accuracy_vs_best_single']:+.3f}"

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
# 21. MEJORES TAREAS INDIVIDUALES
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "REFERENCIA: MEJOR TAREA INDIVIDUAL POR MODELO"
)

print(
    "=" * 100
)


for (
    model_name,
    row

) in best_single_by_model.items():


    print(

        f"{model_name:<15}"
        f" {row['combination']:<8}"
        f" Acc={row['accuracy_mean']:.3f}"
        f" | BA={row['balanced_accuracy_mean']:.3f}"
        f" | AUC={row['roc_auc_mean']:.3f}"

    )


# ============================================================
# 22. GRÁFICO
# ============================================================

plot_df = (

    multitask_ranking
    .head(15)
    .sort_values(
        "balanced_accuracy_mean",
        ascending=True
    )

)


labels = [

    f"{row.combination}\n{row.model}"

    for row
    in plot_df.itertuples()

]


plt.figure(
    figsize=(11, 9)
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
    "Combinaciones multitarea - Top 15"
)


plt.xlim(
    0,
    1
)


plt.tight_layout()


plot_path = (

    OUTPUT_DIR
    / "multitask_top15.png"

)


plt.savefig(

    plot_path,

    dpi=300

)


plt.close()


# ============================================================
# 23. FINAL
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "COMPARACIÓN MULTITAREA FINALIZADA"
)

print(
    "=" * 100
)


print(
    "\nArchivos:"
)


print(
    ranking_path
)

print(
    summary_path
)

print(
    gain_path
)

print(
    best_combo_path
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