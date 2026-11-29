from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

RANDOM_STATE = 42

OUTER_SPLITS = 5
OUTER_REPEATS = 5

INNER_SPLITS = 4

N_ITER_XGB = 20
N_ITER_RF = 20

BOOTSTRAP_ITERATIONS = 2000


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
    / "final_evaluation"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. PIPELINES FINALES
# ============================================================

FINAL_CANDIDATES = {

    "XGBoost_TSK7_9_10": {

        "model_type": "XGBOOST",

        "tasks": (
            7,
            9,
            10
        ),

        "tune": True

    },


    "LightGBM_TSK7_8_9_12": {

        "model_type": "LIGHTGBM",

        "tasks": (
            7,
            8,
            9,
            12
        ),

        "tune": False

    },


    "RandomForest_TSK7_9_12": {

        "model_type": "RANDOM_FOREST",

        "tasks": (
            7,
            9,
            12
        ),

        "tune": True

    },


    "SVM_TSK7_9_12": {

        "model_type": "SVM_RBF",

        "tasks": (
            7,
            9,
            12
        ),

        "tune": False

    }

}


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
    # MEDIAS CIRCULARES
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
    # PREFIJO POR TAREA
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
    "=" * 110
)

print(
    "PASO 18 - EVALUACIÓN FINAL MULTITAREA"
)

print(
    "=" * 110
)


print(
    "\nCohorte final:",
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
# 6. CARGAR TODAS LAS TAREAS NECESARIAS
# ============================================================

ALL_REQUIRED_TASKS = sorted(

    set(

        task

        for candidate
        in FINAL_CANDIDATES.values()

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


    if len(aligned) != len(common):

        raise ValueError(

            f"Error alineando TSK{task_number}"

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
# 7. CONSTRUIR COMBINACIÓN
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
# 8. XGBOOST TUNABLE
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
# 9. RANDOM FOREST TUNABLE
# ============================================================

def build_rf_tunable():

    return Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )

        ),

        (
            "model",

            RandomForestClassifier(

                random_state=RANDOM_STATE,

                n_jobs=1

            )

        )

    ])


# ============================================================
# 10. LIGHTGBM FIJO
# ============================================================

def build_lgbm_fixed():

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
# 11. SVM FIJO
# ============================================================

def build_svm_fixed():

    return Pipeline([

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


# ============================================================
# 12. ESPACIO DE BÚSQUEDA XGBOOST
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
# 13. ESPACIO DE BÚSQUEDA RANDOM FOREST
# ============================================================

RF_PARAM_DISTRIBUTIONS = {

    "model__n_estimators":
        randint(
            300,
            1001
        ),

    "model__max_depth":
        [
            None,
            4,
            6,
            8,
            10,
            12,
            16
        ],

    "model__min_samples_split":
        randint(
            2,
            21
        ),

    "model__min_samples_leaf":
        randint(
            1,
            11
        ),

    "model__max_features":
        [
            "sqrt",
            "log2",
            0.30,
            0.50,
            0.70,
            1.00
        ],

    "model__criterion":
        [
            "gini",
            "entropy",
            "log_loss"
        ],

    "model__class_weight":
        [
            "balanced",
            "balanced_subsample"
        ]

}


# ============================================================
# 14. MÉTRICAS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_score
):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "macro_f1":
            f1_score(

                y_true,
                y_pred,

                average="macro",

                zero_division=0

            ),

        "sensitivity":
            recall_score(

                y_true,
                y_pred,

                pos_label=1,

                zero_division=0

            ),

        "specificity":
            recall_score(

                y_true,
                y_pred,

                pos_label=0,

                zero_division=0

            ),

        "roc_auc":
            roc_auc_score(
                y_true,
                y_score
            )

    }


# ============================================================
# 15. OBTENER SCORE
# ============================================================

def get_score(
    estimator,
    X
):

    if hasattr(
        estimator,
        "predict_proba"
    ):

        return (

            estimator
            .predict_proba(
                X
            )[:, 1]

        )


    if hasattr(
        estimator,
        "decision_function"
    ):

        return (

            estimator
            .decision_function(
                X
            )

        )


    return (

        estimator.predict(
            X
        ).astype(float)

    )


# ============================================================
# 16. OUTER CV FINAL
# ============================================================

outer_cv = RepeatedStratifiedKFold(

    n_splits=OUTER_SPLITS,

    n_repeats=OUTER_REPEATS,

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
    "\nOuter CV final:"
)

print(

    f"Repeated Stratified "
    f"{OUTER_SPLITS}-Fold "
    f"× {OUTER_REPEATS}"

)


print(
    "Total outer folds:",
    len(
        outer_splits
    )
)


print(
    "\nInner CV para XGBoost y RF:"
)

print(
    f"Stratified {INNER_SPLITS}-Fold"
)


print(
    "\nRandomizedSearch:"
)


print(
    f"XGBoost = {N_ITER_XGB}"
)


print(
    f"Random Forest = {N_ITER_RF}"
)


# ============================================================
# 17. ALMACENAMIENTO
# ============================================================

fold_rows = []

prediction_rows = []

params_rows = []


# ============================================================
# 18. EJECUTAR EVALUACIÓN FINAL
# ============================================================

for (
    candidate_name,
    config

) in FINAL_CANDIDATES.items():


    model_type = config[
        "model_type"
    ]


    tasks = config[
        "tasks"
    ]


    tune = config[
        "tune"
    ]


    X = build_combination(
        tasks
    )


    task_string = "+".join(

        f"TSK{task}"

        for task in tasks

    )


    print(
        "\n"
        + "=" * 110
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
        "Tuning interno:",
        "SI" if tune else "NO"
    )


    print(
        "=" * 110
    )


    for outer_number, (
        train_index,
        test_index

    ) in enumerate(
        outer_splits,
        start=1
    ):


        repeat_number = (

            (outer_number - 1)
            //
            OUTER_SPLITS

        ) + 1


        fold_number = (

            (outer_number - 1)
            %
            OUTER_SPLITS

        ) + 1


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
        # XGBOOST
        # ====================================================

        if model_type == "XGBOOST":


            inner_cv = StratifiedKFold(

                n_splits=INNER_SPLITS,

                shuffle=True,

                random_state=(
                    RANDOM_STATE
                    +
                    outer_number
                )

            )


            search = RandomizedSearchCV(

                estimator=(
                    build_xgb_tunable()
                ),

                param_distributions=(
                    XGB_PARAM_DISTRIBUTIONS
                ),

                n_iter=N_ITER_XGB,

                scoring=(
                    "balanced_accuracy"
                ),

                cv=inner_cv,

                random_state=(
                    RANDOM_STATE
                    +
                    outer_number
                ),

                n_jobs=-1,

                refit=True,

                error_score="raise"

            )


            search.fit(
                X_train,
                y_train
            )


            estimator = (
                search.best_estimator_
            )


            inner_best_ba = (
                search.best_score_
            )


            best_params = (
                search.best_params_
            )


        # ====================================================
        # RANDOM FOREST
        # ====================================================

        elif model_type == "RANDOM_FOREST":


            inner_cv = StratifiedKFold(

                n_splits=INNER_SPLITS,

                shuffle=True,

                random_state=(
                    RANDOM_STATE
                    +
                    outer_number
                )

            )


            search = RandomizedSearchCV(

                estimator=(
                    build_rf_tunable()
                ),

                param_distributions=(
                    RF_PARAM_DISTRIBUTIONS
                ),

                n_iter=N_ITER_RF,

                scoring=(
                    "balanced_accuracy"
                ),

                cv=inner_cv,

                random_state=(
                    RANDOM_STATE
                    +
                    outer_number
                ),

                n_jobs=-1,

                refit=True,

                error_score="raise"

            )


            search.fit(
                X_train,
                y_train
            )


            estimator = (
                search.best_estimator_
            )


            inner_best_ba = (
                search.best_score_
            )


            best_params = (
                search.best_params_
            )


        # ====================================================
        # LIGHTGBM FIJO
        # ====================================================

        elif model_type == "LIGHTGBM":


            estimator = (
                build_lgbm_fixed()
            )


            estimator.fit(
                X_train,
                y_train
            )


            inner_best_ba = np.nan

            best_params = {
                "configuration": "baseline_fixed"
            }


        # ====================================================
        # SVM FIJO
        # ====================================================

        elif model_type == "SVM_RBF":


            estimator = (
                build_svm_fixed()
            )


            estimator.fit(
                X_train,
                y_train
            )


            inner_best_ba = np.nan

            best_params = {
                "configuration": "baseline_fixed"
            }


        else:

            raise ValueError(
                model_type
            )


        # ====================================================
        # OUTER TEST
        # ====================================================

        y_pred = estimator.predict(
            X_test
        )


        y_score = get_score(
            estimator,
            X_test
        )


        metrics = calculate_metrics(

            y_test,
            y_pred,
            y_score

        )


        # ====================================================
        # GUARDAR MÉTRICAS DEL FOLD
        # ====================================================

        fold_rows.append({

            "candidate":
                candidate_name,

            "model_type":
                model_type,

            "tasks":
                task_string,

            "n_features":
                X.shape[1],

            "outer_number":
                outer_number,

            "repeat":
                repeat_number,

            "fold":
                fold_number,

            "train_n":
                len(
                    train_index
                ),

            "test_n":
                len(
                    test_index
                ),

            "inner_best_ba":
                inner_best_ba,

            **metrics

        })


        # ====================================================
        # GUARDAR PREDICCIONES OOF
        # ====================================================

        test_participants = (

            common
            .iloc[
                test_index
            ]
            .reset_index(
                drop=True
            )

        )


        for i in range(
            len(
                test_index
            )
        ):


            prediction_rows.append({

                "candidate":
                    candidate_name,

                "model_type":
                    model_type,

                "tasks":
                    task_string,

                "participant_id":
                    test_participants.loc[
                        i,
                        "participant_id"
                    ],

                "group":
                    int(
                        y_test.iloc[
                            i
                        ]
                    ),

                "repeat":
                    repeat_number,

                "fold":
                    fold_number,

                "outer_number":
                    outer_number,

                "y_pred":
                    int(
                        y_pred[
                            i
                        ]
                    ),

                "y_score":
                    float(
                        y_score[
                            i
                        ]
                    )

            })


        # ====================================================
        # GUARDAR PARÁMETROS
        # ====================================================

        params_rows.append({

            "candidate":
                candidate_name,

            "model_type":
                model_type,

            "repeat":
                repeat_number,

            "fold":
                fold_number,

            "outer_number":
                outer_number,

            "inner_best_ba":
                inner_best_ba,

            "best_params":
                json.dumps(
                    best_params,
                    default=str
                )

        })


        print(

            f"Rep {repeat_number}"
            f" Fold {fold_number}"

            f" | Acc="
            f"{metrics['accuracy']:.3f}"

            f" BA="
            f"{metrics['balanced_accuracy']:.3f}"

            f" AUC="
            f"{metrics['roc_auc']:.3f}"

            +

            (
                f" | Inner="
                f"{inner_best_ba:.3f}"

                if tune

                else
                " | Fixed"
            )

        )


# ============================================================
# 19. DATAFRAMES
# ============================================================

folds_df = pd.DataFrame(
    fold_rows
)


predictions_df = pd.DataFrame(
    prediction_rows
)


params_df = pd.DataFrame(
    params_rows
)


# ============================================================
# 20. VALIDAR OOF
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "VALIDACIÓN DE PREDICCIONES OOF"
)

print(
    "=" * 110
)


for candidate_name in FINAL_CANDIDATES.keys():


    subset = predictions_df[

        predictions_df[
            "candidate"
        ]
        ==
        candidate_name

    ]


    counts = (

        subset
        .groupby(
            "participant_id"
        )
        .size()

    )


    print(

        f"{candidate_name}: "
        f"N participantes="
        f"{counts.shape[0]}"
        f" | predicciones por participante "
        f"min={counts.min()}"
        f" max={counts.max()}"

    )


    if counts.shape[0] != len(common):

        raise ValueError(

            f"{candidate_name}: "
            "faltan participantes en OOF."

        )


    if not np.all(
        counts.to_numpy()
        ==
        OUTER_REPEATS
    ):

        raise ValueError(

            f"{candidate_name}: "
            "cada participante debe tener "
            f"{OUTER_REPEATS} predicciones."

        )


# ============================================================
# 21. RESUMEN POR OUTER FOLDS
# ============================================================

METRICS = [

    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "sensitivity",
    "specificity",
    "roc_auc"

]


fold_summary_rows = []


for candidate_name, subset in folds_df.groupby(
    "candidate"
):


    row = {

        "candidate":
            candidate_name,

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


    fold_summary_rows.append(
        row
    )


fold_summary_df = pd.DataFrame(
    fold_summary_rows
)


fold_summary_df = (

    fold_summary_df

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


# ============================================================
# 22. AGREGAR PREDICCIONES POR PARTICIPANTE
# ============================================================

participant_rows = []


for (
    candidate_name,
    participant_id

), subset in predictions_df.groupby(

    [
        "candidate",
        "participant_id"
    ]

):


    true_labels = subset[
        "group"
    ].unique()


    if len(
        true_labels
    ) != 1:

        raise ValueError(

            f"Grupo inconsistente para "
            f"{participant_id}"

        )


    y_true = int(
        true_labels[0]
    )


    # 5 repeticiones -> no puede existir empate 2.5 / 2.5
    vote_mean = subset[
        "y_pred"
    ].mean()


    aggregated_prediction = int(
        vote_mean >= 0.5
    )


    mean_score = subset[
        "y_score"
    ].mean()


    participant_rows.append({

        "candidate":
            candidate_name,

        "model_type":
            subset[
                "model_type"
            ].iloc[0],

        "tasks":
            subset[
                "tasks"
            ].iloc[0],

        "participant_id":
            participant_id,

        "group":
            y_true,

        "n_oof_predictions":
            len(
                subset
            ),

        "positive_vote_fraction":
            vote_mean,

        "y_pred_aggregated":
            aggregated_prediction,

        "mean_oof_score":
            mean_score

    })


participant_predictions_df = pd.DataFrame(
    participant_rows
)


# ============================================================
# 23. MÉTRICAS AGREGADAS POR PARTICIPANTE
# ============================================================

participant_summary_rows = []


for candidate_name, subset in (
    participant_predictions_df.groupby(
        "candidate"
    )
):


    metrics = calculate_metrics(

        subset[
            "group"
        ],

        subset[
            "y_pred_aggregated"
        ],

        subset[
            "mean_oof_score"
        ]

    )


    cm = confusion_matrix(

        subset[
            "group"
        ],

        subset[
            "y_pred_aggregated"
        ],

        labels=[
            0,
            1
        ]

    )


    tn, fp, fn, tp = cm.ravel()


    participant_summary_rows.append({

        "candidate":
            candidate_name,

        "model_type":
            subset[
                "model_type"
            ].iloc[0],

        "tasks":
            subset[
                "tasks"
            ].iloc[0],

        "n_participants":
            len(
                subset
            ),

        **metrics,

        "TN":
            int(tn),

        "FP":
            int(fp),

        "FN":
            int(fn),

        "TP":
            int(tp)

    })


participant_summary_df = pd.DataFrame(
    participant_summary_rows
)


participant_summary_df = (

    participant_summary_df

    .sort_values(

        [
            "balanced_accuracy",
            "accuracy",
            "roc_auc"
        ],

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


# ============================================================
# 24. BOOTSTRAP A NIVEL DE PARTICIPANTE
# ============================================================

def bootstrap_confidence_intervals(
    df,
    n_bootstrap=2000,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )


    y_true = (
        df[
            "group"
        ]
        .to_numpy()
    )


    y_pred = (
        df[
            "y_pred_aggregated"
        ]
        .to_numpy()
    )


    y_score = (
        df[
            "mean_oof_score"
        ]
        .to_numpy()
    )


    n = len(
        df
    )


    bootstrap_metrics = {

        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "sensitivity": [],
        "specificity": [],
        "roc_auc": []

    }


    for _ in range(
        n_bootstrap
    ):


        indices = rng.integers(
            0,
            n,
            size=n
        )


        yt = y_true[
            indices
        ]


        yp = y_pred[
            indices
        ]


        ys = y_score[
            indices
        ]


        # Evitar bootstrap sin ambas clases
        if len(
            np.unique(
                yt
            )
        ) < 2:

            continue


        values = calculate_metrics(

            yt,
            yp,
            ys

        )


        for metric in bootstrap_metrics:

            bootstrap_metrics[
                metric
            ].append(
                values[
                    metric
                ]
            )


    rows = []


    for metric, values in bootstrap_metrics.items():


        values = np.asarray(
            values
        )


        rows.append({

            "metric":
                metric,

            "bootstrap_mean":
                np.mean(
                    values
                ),

            "ci_2_5":
                np.percentile(
                    values,
                    2.5
                ),

            "ci_97_5":
                np.percentile(
                    values,
                    97.5
                ),

            "n_bootstrap_valid":
                len(
                    values
                )

        })


    return pd.DataFrame(
        rows
    )


bootstrap_rows = []


for candidate_name, subset in (
    participant_predictions_df.groupby(
        "candidate"
    )
):


    bootstrap_df = (
        bootstrap_confidence_intervals(

            subset,

            n_bootstrap=(
                BOOTSTRAP_ITERATIONS
            ),

            random_state=(
                RANDOM_STATE
            )

        )
    )


    bootstrap_df.insert(

        0,
        "candidate",
        candidate_name

    )


    bootstrap_rows.append(
        bootstrap_df
    )


bootstrap_ci_df = pd.concat(

    bootstrap_rows,

    ignore_index=True

)


# ============================================================
# 25. GUARDAR CSV
# ============================================================

folds_path = (
    OUTPUT_DIR
    / "final_outer_folds.csv"
)


predictions_path = (
    OUTPUT_DIR
    / "final_oof_predictions_long.csv"
)


participant_predictions_path = (
    OUTPUT_DIR
    / "final_participant_predictions.csv"
)


fold_summary_path = (
    OUTPUT_DIR
    / "final_fold_summary.csv"
)


participant_summary_path = (
    OUTPUT_DIR
    / "final_participant_summary.csv"
)


bootstrap_path = (
    OUTPUT_DIR
    / "final_bootstrap_ci.csv"
)


params_path = (
    OUTPUT_DIR
    / "final_best_params_by_fold.csv"
)


folds_df.to_csv(

    folds_path,

    index=False,

    encoding="utf-8-sig"

)


predictions_df.to_csv(

    predictions_path,

    index=False,

    encoding="utf-8-sig"

)


participant_predictions_df.to_csv(

    participant_predictions_path,

    index=False,

    encoding="utf-8-sig"

)


fold_summary_df.to_csv(

    fold_summary_path,

    index=False,

    encoding="utf-8-sig"

)


participant_summary_df.to_csv(

    participant_summary_path,

    index=False,

    encoding="utf-8-sig"

)


bootstrap_ci_df.to_csv(

    bootstrap_path,

    index=False,

    encoding="utf-8-sig"

)


params_df.to_csv(

    params_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 26. EXCEL FINAL
# ============================================================

excel_path = (
    OUTPUT_DIR
    / "final_evaluation_results.xlsx"
)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:


    fold_summary_df.to_excel(

        writer,

        sheet_name="Fold_Summary",

        index=False

    )


    participant_summary_df.to_excel(

        writer,

        sheet_name="Participant_Summary",

        index=False

    )


    bootstrap_ci_df.to_excel(

        writer,

        sheet_name="Bootstrap_CI",

        index=False

    )


    folds_df.to_excel(

        writer,

        sheet_name="Outer_Folds",

        index=False

    )


    participant_predictions_df.to_excel(

        writer,

        sheet_name="Participant_Predictions",

        index=False

    )


    predictions_df.to_excel(

        writer,

        sheet_name="OOF_Long",

        index=False

    )


    params_df.to_excel(

        writer,

        sheet_name="Best_Params",

        index=False

    )


# ============================================================
# 27. MATRICES DE CONFUSIÓN
# ============================================================

for candidate_name, subset in (
    participant_predictions_df.groupby(
        "candidate"
    )
):


    cm = confusion_matrix(

        subset[
            "group"
        ],

        subset[
            "y_pred_aggregated"
        ],

        labels=[
            0,
            1
        ]

    )


    fig, ax = plt.subplots(
        figsize=(5, 4)
    )


    image = ax.imshow(
        cm
    )


    for i in range(
        cm.shape[0]
    ):

        for j in range(
            cm.shape[1]
        ):

            ax.text(

                j,
                i,
                str(
                    cm[
                        i,
                        j
                    ]
                ),

                ha="center",
                va="center"

            )


    ax.set_xticks(
        [
            0,
            1
        ]
    )


    ax.set_yticks(
        [
            0,
            1
        ]
    )


    ax.set_xticklabels(
        [
            "Pred 0",
            "Pred 1"
        ]
    )


    ax.set_yticklabels(
        [
            "Real 0",
            "Real 1"
        ]
    )


    ax.set_xlabel(
        "Predicción"
    )


    ax.set_ylabel(
        "Clase real"
    )


    ax.set_title(
        f"Matriz de confusión\n"
        f"{candidate_name}"
    )


    fig.colorbar(
        image,
        ax=ax
    )


    plt.tight_layout()


    safe_name = (
        candidate_name
        .replace(
            "+",
            "_"
        )
        .replace(
            " ",
            "_"
        )
    )


    plt.savefig(

        OUTPUT_DIR
        /
        f"confusion_matrix_{safe_name}.png",

        dpi=300

    )


    plt.close()


# ============================================================
# 28. CURVAS ROC AGREGADAS OOF
# ============================================================

plt.figure(
    figsize=(8, 7)
)


for candidate_name, subset in (
    participant_predictions_df.groupby(
        "candidate"
    )
):


    fpr, tpr, _ = roc_curve(

        subset[
            "group"
        ],

        subset[
            "mean_oof_score"
        ]

    )


    auc = roc_auc_score(

        subset[
            "group"
        ],

        subset[
            "mean_oof_score"
        ]

    )


    plt.plot(

        fpr,
        tpr,

        label=(
            f"{candidate_name} "
            f"(AUC={auc:.3f})"
        )

    )


plt.plot(

    [
        0,
        1
    ],

    [
        0,
        1
    ],

    linestyle="--"

)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "Curvas ROC - predicciones OOF agregadas"
)


plt.legend(
    loc="lower right"
)


plt.tight_layout()


roc_path = (
    OUTPUT_DIR
    / "final_roc_curves.png"
)


plt.savefig(
    roc_path,
    dpi=300
)


plt.close()


# ============================================================
# 29. GRÁFICO BALANCED ACCURACY ENTRE OUTER FOLDS
# ============================================================

model_names = (
    fold_summary_df[
        "candidate"
    ]
    .tolist()
)


plot_data = [

    folds_df.loc[

        folds_df[
            "candidate"
        ]
        ==
        candidate,

        "balanced_accuracy"

    ].to_numpy()

    for candidate
    in model_names

]


plt.figure(
    figsize=(11, 6)
)


plt.boxplot(

    plot_data,

    tick_labels=model_names,

    showmeans=True

)


plt.axhline(
    0.5,
    linestyle="--"
)


plt.ylabel(
    "Balanced Accuracy"
)


plt.title(
    "Distribución de Balanced Accuracy en 25 outer folds"
)


plt.xticks(
    rotation=20,
    ha="right"
)


plt.tight_layout()


ba_plot_path = (
    OUTPUT_DIR
    / "final_balanced_accuracy_outer_folds.png"
)


plt.savefig(
    ba_plot_path,
    dpi=300
)


plt.close()


# ============================================================
# 30. MOSTRAR RESUMEN PRINCIPAL
# ============================================================

print(
    "\n\n"
    + "=" * 140
)

print(
    "RESULTADOS FINALES - 25 OUTER FOLDS"
)

print(
    "=" * 140
)


display_rows = []


for _, row in fold_summary_df.iterrows():


    display_rows.append({

        "Model":
            row[
                "candidate"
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
    display_df.to_string(
        index=False
    )
)


# ============================================================
# 31. RESULTADOS OOF AGREGADOS
# ============================================================

print(
    "\n"
    + "=" * 140
)

print(
    "RESULTADOS OOF AGREGADOS POR PARTICIPANTE"
)

print(
    "=" * 140
)


display_participant_rows = []


for _, row in participant_summary_df.iterrows():


    display_participant_rows.append({

        "Model":
            row[
                "candidate"
            ],

        "N":
            int(
                row[
                    "n_participants"
                ]
            ),

        "Accuracy":
            f"{row['accuracy']:.3f}",

        "Balanced Accuracy":
            f"{row['balanced_accuracy']:.3f}",

        "Macro-F1":
            f"{row['macro_f1']:.3f}",

        "Sensitivity":
            f"{row['sensitivity']:.3f}",

        "Specificity":
            f"{row['specificity']:.3f}",

        "ROC-AUC":
            f"{row['roc_auc']:.3f}",

        "TN":
            int(
                row[
                    "TN"
                ]
            ),

        "FP":
            int(
                row[
                    "FP"
                ]
            ),

        "FN":
            int(
                row[
                    "FN"
                ]
            ),

        "TP":
            int(
                row[
                    "TP"
                ]
            )

    })


participant_display_df = pd.DataFrame(
    display_participant_rows
)


print(

    participant_display_df.to_string(
        index=False
    )

)


# ============================================================
# 32. INTERVALOS DE CONFIANZA
# ============================================================

print(
    "\n"
    + "=" * 140
)

print(
    "BOOTSTRAP 95% CI - OOF AGREGADO"
)

print(
    "=" * 140
)


for candidate_name in FINAL_CANDIDATES.keys():


    print(
        f"\n{candidate_name}"
    )


    subset = bootstrap_ci_df[

        bootstrap_ci_df[
            "candidate"
        ]
        ==
        candidate_name

    ]


    for _, row in subset.iterrows():


        print(

            f"  {row['metric']:<20}"
            f" "
            f"{row['bootstrap_mean']:.3f}"
            f" "
            f"["
            f"{row['ci_2_5']:.3f}, "
            f"{row['ci_97_5']:.3f}"
            f"]"

        )


# ============================================================
# 33. FINAL
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "PASO 18 FINALIZADO"
)

print(
    "=" * 110
)


print(
    "\nArchivos generados:"
)


print(
    fold_summary_path
)


print(
    participant_summary_path
)


print(
    bootstrap_path
)


print(
    folds_path
)


print(
    predictions_path
)


print(
    participant_predictions_path
)


print(
    params_path
)


print(
    excel_path
)


print(
    roc_path
)


print(
    ba_plot_path
)