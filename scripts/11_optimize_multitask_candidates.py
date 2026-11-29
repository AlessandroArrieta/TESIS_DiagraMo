from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import (
    randint,
    uniform,
    loguniform
)

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42

N_ITER = 20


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
    / "multitask_optimization"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CANDIDATOS DEFINIDOS DESPUÉS DEL PASO 16 / 16b
# ============================================================

CANDIDATES = {

    # Mayor rendimiento exploratorio después de agregar TSK8
    "LGBM_TSK7_8_9_12": {

        "model_type": "LIGHTGBM",

        "tasks": (
            7,
            8,
            9,
            12
        )

    },


    # Mayor rendimiento exploratorio XGBoost
    "XGB_TSK7_9_12": {

        "model_type": "XGBOOST",

        "tasks": (
            7,
            9,
            12
        )

    },


    # Modelo más parsimonioso:
    # solo 2 tareas / 106 features
    "XGB_TSK9_10": {

        "model_type": "XGBOOST",

        "tasks": (
            9,
            10
        )

    },


    # Buen ROC-AUC exploratorio
    "XGB_TSK7_9_10": {

        "model_type": "XGBOOST",

        "tasks": (
            7,
            9,
            10
        )

    }

}


# ============================================================
# 3. XGBOOST CON BALANCE AUTOMÁTICO
# ============================================================

class AutoBalancedXGBClassifier(
    XGBClassifier
):
    """
    Calcula scale_pos_weight solamente con el y
    recibido durante cada fit().

    Así el peso de clases se aprende únicamente
    sobre TRAIN dentro de cada fold.
    """

    def fit(
        self,
        X,
        y,
        **kwargs
    ):

        y_array = np.asarray(
            y
        )


        n_negative = int(

            np.sum(
                y_array == 0
            )

        )


        n_positive = int(

            np.sum(
                y_array == 1
            )

        )


        if n_positive > 0:

            scale_pos_weight = (

                n_negative
                /
                n_positive

            )

        else:

            scale_pos_weight = 1.0


        self.set_params(

            scale_pos_weight=(
                scale_pos_weight
            )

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

            X[
                feature
            ]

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

            columns=[
                feature
            ]

        )


    # --------------------------------------------------------
    # PREFIJO PARA IDENTIFICAR LA TAREA
    # --------------------------------------------------------

    X = X.add_prefix(

        f"TSK{task_number}__"

    )


    return X


# ============================================================
# 5. COHORTE COMÚN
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
    "PASO 17 - OPTIMIZACIÓN MULTITAREA"
)

print(
    "=" * 100
)


print(
    "\nCohorte común:",
    len(common)
)


print(
    "\nDistribución de clases:"
)


print(

    y.value_counts()
    .sort_index()

)


# ============================================================
# 6. TAREAS QUE NECESITAMOS CARGAR
# ============================================================

ALL_REQUIRED_TASKS = sorted(

    set(

        task

        for candidate
        in CANDIDATES.values()

        for task
        in candidate[
            "tasks"
        ]

    )

)


print(
    "\nTareas requeridas:",
    ALL_REQUIRED_TASKS
)


# ============================================================
# 7. CARGAR Y ALINEAR FEATURES
# ============================================================

task_features = {}


for task_number in ALL_REQUIRED_TASKS:


    task_path = (

        FEATURES_DIR
        /
        f"TSK{task_number}_features.csv"

    )


    df = pd.read_csv(
        task_path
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

            f"TSK{task_number}: "
            "error al alinear la cohorte común."

        )


    X_task = prepare_task_features(

        aligned,
        task_number

    )


    task_features[
        task_number
    ] = (

        X_task
        .reset_index(
            drop=True
        )

    )


    print(

        f"TSK{task_number}: "
        f"{X_task.shape[1]} features"

    )


# ============================================================
# 8. CONSTRUIR COMBINACIÓN
# ============================================================

def build_combination(
    tasks
):

    X = pd.concat(

        [

            task_features[
                task
            ]

            for task
            in tasks

        ],

        axis=1

    )


    return X


# ============================================================
# 9. BASELINE XGBOOST
# ============================================================

def build_xgb_baseline():

    return Pipeline([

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

                min_child_weight=1,

                gamma=0.0,

                subsample=1.0,

                colsample_bytree=1.0,

                reg_alpha=0.0,

                reg_lambda=1.0,

                eval_metric="logloss",

                random_state=RANDOM_STATE,

                n_jobs=1,

                verbosity=0

            )

        )

    ])


# ============================================================
# 10. XGBOOST PARA TUNING
# ============================================================

def build_xgb_tunable():

    return Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )

        ),

        (
            "model",

            AutoBalancedXGBClassifier(

                eval_metric="logloss",

                random_state=RANDOM_STATE,

                n_jobs=1,

                verbosity=0

            )

        )

    ])


# ============================================================
# 11. BASELINE LIGHTGBM
# ============================================================

def build_lgbm_baseline():

    return Pipeline([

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


# ============================================================
# 12. LIGHTGBM PARA TUNING
# ============================================================

def build_lgbm_tunable():

    return Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )

        ),

        (
            "model",

            LGBMClassifier(

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=1,

                verbosity=-1,

                # Necesario para que subsample tenga efecto
                subsample_freq=1

            )

        )

    ])


# ============================================================
# 13. ESPACIO XGBOOST
# ============================================================

XGB_PARAM_DISTRIBUTIONS = {

    "model__n_estimators":

        randint(
            100,
            601
        ),


    "model__max_depth":

        [
            2,
            3,
            4,
            5,
            6
        ],


    "model__learning_rate":

        loguniform(
            0.01,
            0.20
        ),


    "model__min_child_weight":

        randint(
            1,
            13
        ),


    "model__gamma":

        loguniform(
            1e-4,
            3.0
        ),


    "model__subsample":

        uniform(
            0.65,
            0.35
        ),


    "model__colsample_bytree":

        uniform(
            0.50,
            0.50
        ),


    "model__reg_alpha":

        loguniform(
            1e-4,
            10.0
        ),


    "model__reg_lambda":

        loguniform(
            0.1,
            30.0
        )

}


# ============================================================
# 14. ESPACIO LIGHTGBM
# ============================================================

LGBM_PARAM_DISTRIBUTIONS = {

    "model__n_estimators":

        randint(
            100,
            601
        ),


    "model__num_leaves":

        randint(
            7,
            65
        ),


    "model__max_depth":

        [
            -1,
            3,
            4,
            5,
            6,
            7
        ],


    "model__learning_rate":

        loguniform(
            0.01,
            0.20
        ),


    "model__min_child_samples":

        randint(
            8,
            51
        ),


    "model__subsample":

        uniform(
            0.65,
            0.35
        ),


    "model__colsample_bytree":

        uniform(
            0.50,
            0.50
        ),


    "model__reg_alpha":

        loguniform(
            1e-4,
            10.0
        ),


    "model__reg_lambda":

        loguniform(
            0.1,
            30.0
        )

}


# ============================================================
# 15. CONSTRUCTOR SEGÚN MODELO
# ============================================================

def build_baseline(
    model_type
):

    if model_type == "XGBOOST":

        return build_xgb_baseline()


    if model_type == "LIGHTGBM":

        return build_lgbm_baseline()


    raise ValueError(

        f"Modelo desconocido: "
        f"{model_type}"

    )


def build_tunable(
    model_type
):

    if model_type == "XGBOOST":

        return build_xgb_tunable()


    if model_type == "LIGHTGBM":

        return build_lgbm_tunable()


    raise ValueError(

        f"Modelo desconocido: "
        f"{model_type}"

    )


def get_param_distribution(
    model_type
):

    if model_type == "XGBOOST":

        return XGB_PARAM_DISTRIBUTIONS


    if model_type == "LIGHTGBM":

        return LGBM_PARAM_DISTRIBUTIONS


    raise ValueError(

        f"Modelo desconocido: "
        f"{model_type}"

    )


# ============================================================
# 16. MÉTRICAS
# ============================================================

def calculate_metrics(
    estimator,
    X_test,
    y_test
):

    y_pred = estimator.predict(
        X_test
    )


    y_score = (

        estimator
        .predict_proba(
            X_test
        )[:, 1]

    )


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
# 17. OUTER CV
# ============================================================

outer_cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=2,

    random_state=RANDOM_STATE

)


outer_splits = list(

    outer_cv.split(

        common[
            "participant_id"
        ],

        y

    )

)


print(
    "\nOuter CV:"
)

print(
    "Repeated Stratified 5-Fold × 2"
)

print(
    "Total outer folds:",
    len(
        outer_splits
    )
)


print(
    "\nInner CV:"
)

print(
    "Stratified 4-Fold"
)


print(
    "\nRandomizedSearch:"
)

print(
    N_ITER,
    "configuraciones por fold"
)


# ============================================================
# 18. RESULTADOS
# ============================================================

fold_rows = []

params_rows = []


# ============================================================
# 19. EJECUTAR CANDIDATOS
# ============================================================

for (
    candidate_name,
    candidate_config

) in CANDIDATES.items():


    model_type = candidate_config[
        "model_type"
    ]


    tasks = candidate_config[
        "tasks"
    ]


    X = build_combination(
        tasks
    )


    task_string = "+".join(

        f"TSK{x}"

        for x in tasks

    )


    print(
        "\n"
        + "=" * 105
    )


    print(
        candidate_name
    )


    print(
        "Modelo:",
        model_type
    )


    print(
        "Tareas:",
        task_string
    )


    print(
        "Features:",
        X.shape[1]
    )


    print(
        "=" * 105
    )


    for fold_number, (
        train_index,
        test_index

    ) in enumerate(
        outer_splits,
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


        # ====================================================
        # A. BASELINE
        # ====================================================

        baseline = build_baseline(
            model_type
        )


        baseline.fit(
            X_train,
            y_train
        )


        baseline_metrics = (
            calculate_metrics(

                baseline,
                X_test,
                y_test

            )
        )


        fold_rows.append({

            "candidate":
                candidate_name,

            "model_type":
                model_type,

            "tasks":
                task_string,

            "n_features":
                X.shape[1],

            "version":
                "BASELINE",

            "outer_fold":
                fold_number,

            "inner_best_ba":
                np.nan,

            **baseline_metrics

        })


        # ====================================================
        # B. INNER CV
        # ====================================================

        inner_cv = StratifiedKFold(

            n_splits=4,

            shuffle=True,

            random_state=(
                RANDOM_STATE
                +
                fold_number
            )

        )


        # ====================================================
        # C. RANDOMIZED SEARCH
        # ====================================================

        search = RandomizedSearchCV(

            estimator=(
                build_tunable(
                    model_type
                )
            ),

            param_distributions=(
                get_param_distribution(
                    model_type
                )
            ),

            n_iter=N_ITER,

            scoring=(
                "balanced_accuracy"
            ),

            cv=inner_cv,

            random_state=(
                RANDOM_STATE
                +
                fold_number
            ),

            n_jobs=-1,

            refit=True,

            return_train_score=False,

            error_score="raise"

        )


        search.fit(
            X_train,
            y_train
        )


        tuned = (
            search.best_estimator_
        )


        tuned_metrics = (
            calculate_metrics(

                tuned,
                X_test,
                y_test

            )
        )


        fold_rows.append({

            "candidate":
                candidate_name,

            "model_type":
                model_type,

            "tasks":
                task_string,

            "n_features":
                X.shape[1],

            "version":
                "TUNED",

            "outer_fold":
                fold_number,

            "inner_best_ba":
                search.best_score_,

            **tuned_metrics

        })


        params_rows.append({

            "candidate":
                candidate_name,

            "model_type":
                model_type,

            "tasks":
                task_string,

            "outer_fold":
                fold_number,

            "inner_best_ba":
                search.best_score_,

            "best_params":
                json.dumps(

                    search.best_params_,

                    default=str

                )

        })


        print(

            f"Fold {fold_number:02d}"

            f" | Baseline "
            f"Acc={baseline_metrics['accuracy']:.3f}"
            f" BA={baseline_metrics['balanced_accuracy']:.3f}"

            f" | Tuned "
            f"Acc={tuned_metrics['accuracy']:.3f}"
            f" BA={tuned_metrics['balanced_accuracy']:.3f}"

            f" | Inner="
            f"{search.best_score_:.3f}"

        )


# ============================================================
# 20. DATAFRAMES
# ============================================================

folds_df = pd.DataFrame(
    fold_rows
)


params_df = pd.DataFrame(
    params_rows
)


# ============================================================
# 21. RESUMEN GENERAL
# ============================================================

METRICS = [

    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "sensitivity",
    "specificity",
    "roc_auc"

]


summary_rows = []


for (
    candidate,
    version

), subset in folds_df.groupby(

    [
        "candidate",
        "version"
    ]

):


    row = {

        "candidate":
            candidate,

        "version":
            version,

        "model_type":
            subset[
                "model_type"
            ].iloc[0],

        "tasks":
            subset[
                "tasks"
            ].iloc[0],

        "n_features":
            int(
                subset[
                    "n_features"
                ].iloc[0]
            ),

        "n_outer_folds":
            len(
                subset
            )

    }


    for metric in METRICS:


        row[
            f"{metric}_mean"
        ] = (

            subset[
                metric
            ]
            .mean()

        )


        row[
            f"{metric}_std"
        ] = (

            subset[
                metric
            ]
            .std(
                ddof=1
            )

        )


    summary_rows.append(
        row
    )


summary_df = pd.DataFrame(
    summary_rows
)


# ============================================================
# 22. GANANCIA BASELINE VS TUNED
# ============================================================

gain_rows = []


for candidate_name in CANDIDATES.keys():


    baseline = folds_df[

        (
            folds_df[
                "candidate"
            ]
            ==
            candidate_name
        )

        &

        (
            folds_df[
                "version"
            ]
            ==
            "BASELINE"
        )

    ].sort_values(
        "outer_fold"
    )


    tuned = folds_df[

        (
            folds_df[
                "candidate"
            ]
            ==
            candidate_name
        )

        &

        (
            folds_df[
                "version"
            ]
            ==
            "TUNED"
        )

    ].sort_values(
        "outer_fold"
    )


    delta_accuracy = (

        tuned[
            "accuracy"
        ].to_numpy()

        -

        baseline[
            "accuracy"
        ].to_numpy()

    )


    delta_ba = (

        tuned[
            "balanced_accuracy"
        ].to_numpy()

        -

        baseline[
            "balanced_accuracy"
        ].to_numpy()

    )


    delta_auc = (

        tuned[
            "roc_auc"
        ].to_numpy()

        -

        baseline[
            "roc_auc"
        ].to_numpy()

    )


    gain_rows.append({

        "candidate":
            candidate_name,

        "model_type":
            baseline[
                "model_type"
            ].iloc[0],

        "tasks":
            baseline[
                "tasks"
            ].iloc[0],

        "n_features":
            int(
                baseline[
                    "n_features"
                ].iloc[0]
            ),


        # Accuracy
        "baseline_accuracy":
            baseline[
                "accuracy"
            ].mean(),

        "tuned_accuracy":
            tuned[
                "accuracy"
            ].mean(),

        "accuracy_gain":
            delta_accuracy.mean(),


        # Balanced Accuracy
        "baseline_ba":
            baseline[
                "balanced_accuracy"
            ].mean(),

        "tuned_ba":
            tuned[
                "balanced_accuracy"
            ].mean(),

        "ba_gain":
            delta_ba.mean(),

        "ba_gain_median":
            np.median(
                delta_ba
            ),

        "ba_improved_folds":
            int(
                np.sum(
                    delta_ba > 0
                )
            ),

        "ba_equal_folds":
            int(
                np.sum(
                    delta_ba == 0
                )
            ),

        "ba_worse_folds":
            int(
                np.sum(
                    delta_ba < 0
                )
            ),


        # ROC-AUC
        "baseline_auc":
            baseline[
                "roc_auc"
            ].mean(),

        "tuned_auc":
            tuned[
                "roc_auc"
            ].mean(),

        "auc_gain":
            delta_auc.mean(),

        "auc_improved_folds":
            int(
                np.sum(
                    delta_auc > 0
                )
            ),


        # Final tuned metrics
        "tuned_macro_f1":
            tuned[
                "macro_f1"
            ].mean(),

        "tuned_sensitivity":
            tuned[
                "sensitivity"
            ].mean(),

        "tuned_specificity":
            tuned[
                "specificity"
            ].mean()

    })


gain_df = pd.DataFrame(
    gain_rows
)


gain_df = gain_df.sort_values(

    [
        "tuned_ba",
        "tuned_accuracy",
        "tuned_auc"
    ],

    ascending=False

).reset_index(
    drop=True
)


# ============================================================
# 23. FRECUENCIA DE PARÁMETROS
# ============================================================

#
# Dejamos best_params_by_fold.csv completo.
#
# No vamos a fabricar un único "mejor parámetro"
# mirando los outer test.
#
# Los parámetros del modelo final se volverán a
# elegir internamente en el paso 18.
#


# ============================================================
# 24. GUARDAR RESULTADOS
# ============================================================

folds_path = (

    OUTPUT_DIR
    / "optimization_folds.csv"

)


summary_path = (

    OUTPUT_DIR
    / "optimization_summary.csv"

)


gain_path = (

    OUTPUT_DIR
    / "optimization_gain.csv"

)


params_path = (

    OUTPUT_DIR
    / "best_params_by_fold.csv"

)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"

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


params_df.to_csv(

    params_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 25. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "multitask_optimization_results.xlsx"

)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    gain_df.to_excel(

        writer,

        sheet_name="Gain",

        index=False

    )


    summary_df.to_excel(

        writer,

        sheet_name="Summary",

        index=False

    )


    folds_df.to_excel(

        writer,

        sheet_name="Outer_Folds",

        index=False

    )


    params_df.to_excel(

        writer,

        sheet_name="Best_Params",

        index=False

    )


# ============================================================
# 26. MOSTRAR RESULTADOS
# ============================================================

print(
    "\n\n"
    + "=" * 125
)

print(
    "RESULTADOS DE OPTIMIZACIÓN MULTITAREA"
)

print(
    "=" * 125
)


display_rows = []


for _, row in gain_df.iterrows():


    display_rows.append({

        "Candidate":
            row[
                "candidate"
            ],

        "Model":
            row[
                "model_type"
            ],

        "Tasks":
            row[
                "tasks"
            ],

        "Features":
            int(
                row[
                    "n_features"
                ]
            ),

        "Baseline Acc":
            f"{row['baseline_accuracy']:.3f}",

        "Tuned Acc":
            f"{row['tuned_accuracy']:.3f}",

        "Δ Acc":
            f"{row['accuracy_gain']:+.3f}",

        "Baseline BA":
            f"{row['baseline_ba']:.3f}",

        "Tuned BA":
            f"{row['tuned_ba']:.3f}",

        "Δ BA":
            f"{row['ba_gain']:+.3f}",

        "BA improved":
            (
                f"{int(row['ba_improved_folds'])}"
                "/10"
            ),

        "Sensitivity":
            f"{row['tuned_sensitivity']:.3f}",

        "Specificity":
            f"{row['tuned_specificity']:.3f}",

        "Baseline AUC":
            f"{row['baseline_auc']:.3f}",

        "Tuned AUC":
            f"{row['tuned_auc']:.3f}",

        "Δ AUC":
            f"{row['auc_gain']:+.3f}"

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
# 27. DETALLE POR CANDIDATO
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "DETALLE BASELINE VS TUNED"
)

print(
    "=" * 110
)


for _, row in gain_df.iterrows():


    print(
        f"\n{row['candidate']}"
    )


    print(
        f"  Modelo: "
        f"{row['model_type']}"
    )


    print(
        f"  Tareas: "
        f"{row['tasks']}"
    )


    print(
        f"  Features: "
        f"{int(row['n_features'])}"
    )


    print(

        f"  Accuracy: "
        f"{row['baseline_accuracy']:.3f}"
        f" -> "
        f"{row['tuned_accuracy']:.3f}"
        f" "
        f"({row['accuracy_gain']:+.3f})"

    )


    print(

        f"  Balanced Accuracy: "
        f"{row['baseline_ba']:.3f}"
        f" -> "
        f"{row['tuned_ba']:.3f}"
        f" "
        f"({row['ba_gain']:+.3f})"

    )


    print(

        f"  BA mejoró en "
        f"{int(row['ba_improved_folds'])}/10 folds"
        f", igual en "
        f"{int(row['ba_equal_folds'])}/10"
        f", empeoró en "
        f"{int(row['ba_worse_folds'])}/10"

    )


    print(

        f"  Sensibilidad tuned: "
        f"{row['tuned_sensitivity']:.3f}"

    )


    print(

        f"  Especificidad tuned: "
        f"{row['tuned_specificity']:.3f}"

    )


    print(

        f"  ROC-AUC: "
        f"{row['baseline_auc']:.3f}"
        f" -> "
        f"{row['tuned_auc']:.3f}"
        f" "
        f"({row['auc_gain']:+.3f})"

    )


# ============================================================
# 28. FINAL
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "PASO 17 FINALIZADO"
)

print(
    "=" * 100
)


print(
    "\nArchivos generados:"
)


print(
    gain_path
)

print(
    summary_path
)

print(
    folds_path
)

print(
    params_path
)

print(
    excel_path
)