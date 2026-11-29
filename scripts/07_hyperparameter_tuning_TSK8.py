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

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score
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

N_ITER = 20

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
    / "hyperparameter_tuning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. FILTRO SPEARMAN
# ============================================================

class SpearmanCorrelationFilter(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        threshold=0.90
    ):

        self.threshold = threshold


    def fit(
        self,
        X,
        y=None
    ):

        if isinstance(
            X,
            pd.DataFrame
        ):

            X_df = X.copy()

            self.feature_names_in_ = np.asarray(
                X.columns,
                dtype=object
            )

        else:

            X = np.asarray(X)

            self.feature_names_in_ = np.asarray(
                [
                    f"x{i}"
                    for i in range(
                        X.shape[1]
                    )
                ],
                dtype=object
            )

            X_df = pd.DataFrame(
                X,
                columns=self.feature_names_in_
            )


        correlation_matrix = (
            X_df
            .corr(
                method="spearman"
            )
            .abs()
        )


        upper_triangle = (
            correlation_matrix.where(

                np.triu(
                    np.ones(
                        correlation_matrix.shape
                    ),
                    k=1
                ).astype(bool)

            )
        )


        self.drop_columns_ = [

            column

            for column
            in upper_triangle.columns

            if np.any(
                upper_triangle[column]
                >= self.threshold
            )

        ]


        self.keep_columns_ = [

            column

            for column
            in self.feature_names_in_

            if column
            not in self.drop_columns_

        ]


        self.keep_indices_ = [

            index

            for index, column
            in enumerate(
                self.feature_names_in_
            )

            if column
            in self.keep_columns_

        ]


        return self


    def transform(
        self,
        X
    ):

        if isinstance(
            X,
            pd.DataFrame
        ):

            return X.loc[
                :,
                self.keep_columns_
            ]

        X = np.asarray(X)

        return X[
            :,
            self.keep_indices_
        ]


# ============================================================
# 3. XGBOOST CON BALANCE AUTOMÁTICO
# ============================================================

class AutoBalancedXGBClassifier(
    XGBClassifier
):
    """
    Calcula scale_pos_weight usando solamente
    el y recibido en cada fit().

    De esa forma, cada inner fold calcula
    el peso únicamente con su propio TRAIN.
    """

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
# 4. CARGAR DATOS
# ============================================================

df = pd.read_csv(
    FEATURES_FILE
)


print("=" * 85)
print("HYPERPARAMETER TUNING - TSK8")
print("=" * 85)


print(
    "\nDimensiones:",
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
# 5. X / y
# ============================================================

y = (
    df["group"]
    .astype(int)
)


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
# 6. REDUNDANCIAS DETERMINÍSTICAS
# ============================================================

redundant_features = [

    "direction_resultant_length",
    "azimuth_resultant_length"

]


X = X.drop(
    columns=[
        column
        for column
        in redundant_features
        if column in X.columns
    ]
)


# ============================================================
# 7. VARIABLES CIRCULARES
# ============================================================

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
    "Features finales:",
    X.shape[1]
)


# ============================================================
# 8. CONTROL DE CALIDAD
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
    "\nNaN:",
    missing
)


print(
    "Infinitos:",
    infinite
)


if missing > 0:

    raise ValueError(
        "X contiene valores faltantes."
    )


if infinite > 0:

    raise ValueError(
        "X contiene infinitos."
    )


# ============================================================
# 9. MODELOS BASE
# ============================================================

def random_forest_model():

    return RandomForestClassifier(

        n_estimators=300,

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=1

    )


def svm_model():

    return SVC(

        kernel="rbf",

        C=1.0,

        gamma="scale",

        class_weight="balanced",

        probability=False,

        random_state=RANDOM_STATE

    )


def xgboost_model():

    return AutoBalancedXGBClassifier(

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


def lightgbm_model():

    return LGBMClassifier(

        n_estimators=100,

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=1,

        verbosity=-1

    )


# ============================================================
# 10. PIPELINES
# ============================================================

def rf_pipeline():

    return Pipeline([

        (
            "model",
            random_forest_model()
        )

    ])


def svm_pipeline():

    return Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            svm_model()
        )

    ])


def xgb_pipeline():

    return Pipeline([

        (
            "model",
            xgboost_model()
        )

    ])


def lgbm_full_pipeline():

    return Pipeline([

        (
            "model",
            lightgbm_model()
        )

    ])


def lgbm_corr_pipeline():

    return Pipeline([

        (
            "correlation_filter",
            SpearmanCorrelationFilter(
                threshold=0.90
            )
        ),

        (
            "model",
            lightgbm_model()
        )

    ])


# ============================================================
# 11. ESPACIOS DE BÚSQUEDA
# ============================================================

rf_params = {

    "model__n_estimators":
        randint(
            200,
            801
        ),

    "model__max_depth":
        [
            None,
            4,
            6,
            8,
            10,
            12
        ],

    "model__min_samples_split":
        [
            2,
            4,
            6,
            10
        ],

    "model__min_samples_leaf":
        [
            1,
            2,
            3,
            4
        ],

    "model__max_features":
        [
            "sqrt",
            "log2",
            0.4,
            0.6,
            0.8
        ],

    "model__criterion":
        [
            "gini",
            "entropy"
        ]

}


svm_params = {

    "model__C":
        loguniform(
            1e-2,
            1e3
        ),

    "model__gamma":
        loguniform(
            1e-4,
            1
        )

}


xgb_params = {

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
            0.30
        ),

    "model__min_child_weight":
        randint(
            1,
            11
        ),

    "model__subsample":
        uniform(
            0.60,
            0.40
        ),

    "model__colsample_bytree":
        uniform(
            0.60,
            0.40
        ),

    "model__reg_alpha":
        loguniform(
            1e-4,
            10
        ),

    "model__reg_lambda":
        loguniform(
            0.1,
            20
        )

}


lgbm_params = {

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
            5,
            7,
            10
        ],

    "model__learning_rate":
        loguniform(
            0.01,
            0.20
        ),

    "model__min_child_samples":
        randint(
            5,
            51
        ),

    "model__subsample":
        uniform(
            0.60,
            0.40
        ),

    "model__colsample_bytree":
        uniform(
            0.60,
            0.40
        ),

    "model__reg_alpha":
        loguniform(
            1e-4,
            10
        ),

    "model__reg_lambda":
        loguniform(
            0.1,
            20
        )

}


# ============================================================
# 12. CANDIDATOS
# ============================================================

CANDIDATES = {

    "Random Forest FULL": {

        "pipeline":
            rf_pipeline,

        "params":
            rf_params

    },


    "SVM RBF FULL": {

        "pipeline":
            svm_pipeline,

        "params":
            svm_params

    },


    "XGBoost FULL": {

        "pipeline":
            xgb_pipeline,

        "params":
            xgb_params

    },


    "LightGBM FULL": {

        "pipeline":
            lgbm_full_pipeline,

        "params":
            lgbm_params

    },


    "LightGBM CORR": {

        "pipeline":
            lgbm_corr_pipeline,

        "params":
            lgbm_params

    }

}


# ============================================================
# 13. MÉTRICAS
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
# 14. OUTER CV
# ============================================================

outer_cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=2,

    random_state=RANDOM_STATE

)


outer_splits = list(
    outer_cv.split(
        X,
        y
    )
)


print(
    "\nOuter CV:"
)

print(
    "5 folds × 2 repeticiones"
)

print(
    "Total outer folds:",
    len(outer_splits)
)


print(
    "\nInner CV:"
)

print(
    "4-Fold Stratified"
)


print(
    "\nConfiguraciones aleatorias por búsqueda:",
    N_ITER
)


# ============================================================
# 15. RESULTADOS
# ============================================================

outer_rows = []

params_rows = []


# ============================================================
# 16. EJECUTAR
# ============================================================

for candidate_name, config in CANDIDATES.items():


    print(
        "\n"
        + "=" * 85
    )

    print(
        candidate_name
    )

    print(
        "=" * 85
    )


    for fold_number, (
        train_index,
        test_index

    ) in enumerate(
        outer_splits,
        start=1
    ):


        print(
            f"\nOuter fold "
            f"{fold_number}/"
            f"{len(outer_splits)}"
        )


        X_train = X.iloc[
            train_index
        ].copy()


        X_test = X.iloc[
            test_index
        ].copy()


        y_train = y.iloc[
            train_index
        ]


        y_test = y.iloc[
            test_index
        ]


        # ====================================================
        # BASELINE EN EL MISMO OUTER FOLD
        # ====================================================

        baseline_model = (
            config[
                "pipeline"
            ]()
        )


        baseline_model.fit(
            X_train,
            y_train
        )


        baseline_metrics = (
            calculate_metrics(

                baseline_model,

                X_test,

                y_test

            )
        )


        outer_rows.append({

            "candidate":
                candidate_name,

            "version":
                "BASELINE",

            "outer_fold":
                fold_number,

            "inner_best_score":
                np.nan,

            **baseline_metrics

        })


        # ====================================================
        # INNER CV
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


        search = RandomizedSearchCV(

            estimator=(
                config[
                    "pipeline"
                ]()
            ),

            param_distributions=(
                config[
                    "params"
                ]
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

            error_score="raise",

            return_train_score=False

        )


        search.fit(
            X_train,
            y_train
        )


        best_model = (
            search.best_estimator_
        )


        tuned_metrics = (
            calculate_metrics(

                best_model,

                X_test,

                y_test

            )
        )


        outer_rows.append({

            "candidate":
                candidate_name,

            "version":
                "TUNED",

            "outer_fold":
                fold_number,

            "inner_best_score":
                search.best_score_,

            **tuned_metrics

        })


        params_rows.append({

            "candidate":
                candidate_name,

            "outer_fold":
                fold_number,

            "inner_best_balanced_accuracy":
                search.best_score_,

            "best_params":
                json.dumps(
                    search.best_params_,
                    default=str
                )

        })


        print(

            f"Baseline BA = "
            f"{baseline_metrics['balanced_accuracy']:.3f}"
            f" | Tuned BA = "
            f"{tuned_metrics['balanced_accuracy']:.3f}"
            f" | Inner best = "
            f"{search.best_score_:.3f}"

        )


# ============================================================
# 17. DATAFRAMES
# ============================================================

outer_df = pd.DataFrame(
    outer_rows
)


params_df = pd.DataFrame(
    params_rows
)


# ============================================================
# 18. RESUMEN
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
    candidate,
    version

), subset in outer_df.groupby(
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

        "n_outer_folds":
            len(subset)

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
# 19. GANANCIA DEL TUNING
# ============================================================

gain_rows = []


for candidate in CANDIDATES.keys():


    baseline = outer_df[

        (
            outer_df["candidate"]
            == candidate
        )

        &

        (
            outer_df["version"]
            == "BASELINE"
        )

    ].sort_values(
        "outer_fold"
    )


    tuned = outer_df[

        (
            outer_df["candidate"]
            == candidate
        )

        &

        (
            outer_df["version"]
            == "TUNED"
        )

    ].sort_values(
        "outer_fold"
    )


    differences = (

        tuned[
            "balanced_accuracy"
        ].values

        -

        baseline[
            "balanced_accuracy"
        ].values

    )


    gain_rows.append({

        "candidate":
            candidate,

        "baseline_ba_mean":
            baseline[
                "balanced_accuracy"
            ].mean(),

        "tuned_ba_mean":
            tuned[
                "balanced_accuracy"
            ].mean(),

        "mean_gain":
            differences.mean(),

        "median_gain":
            np.median(
                differences
            ),

        "improved_folds":
            int(
                np.sum(
                    differences > 0
                )
            ),

        "equal_folds":
            int(
                np.sum(
                    differences == 0
                )
            ),

        "worse_folds":
            int(
                np.sum(
                    differences < 0
                )
            )

    })


gain_df = pd.DataFrame(
    gain_rows
)


gain_df = gain_df.sort_values(
    "tuned_ba_mean",
    ascending=False
)


# ============================================================
# 20. ORDENAR RESUMEN
# ============================================================

summary_df = summary_df.sort_values(

    [
        "version",
        "balanced_accuracy_mean"
    ],

    ascending=[
        False,
        False
    ]

)


# ============================================================
# 21. GUARDAR
# ============================================================

outer_path = (
    OUTPUT_DIR
    / "tuning_outer_folds.csv"
)


summary_path = (
    OUTPUT_DIR
    / "tuning_summary.csv"
)


params_path = (
    OUTPUT_DIR
    / "best_params_by_fold.csv"
)


gain_path = (
    OUTPUT_DIR
    / "tuning_gain.csv"
)


outer_df.to_csv(

    outer_path,

    index=False,

    encoding="utf-8-sig"

)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)


params_df.to_csv(

    params_path,

    index=False,

    encoding="utf-8-sig"

)


gain_df.to_csv(

    gain_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 22. EXCEL
# ============================================================

excel_path = (
    OUTPUT_DIR
    / "hyperparameter_tuning_results.xlsx"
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


    gain_df.to_excel(

        writer,

        sheet_name="Gain",

        index=False

    )


    outer_df.to_excel(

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
# 23. MOSTRAR RESUMEN TUNED
# ============================================================

tuned_summary = summary_df[

    summary_df[
        "version"
    ] == "TUNED"

].sort_values(

    "balanced_accuracy_mean",

    ascending=False

)


display_rows = []


for _, row in tuned_summary.iterrows():

    display_rows.append({

        "Candidate":
            row["candidate"],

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
    + "=" * 110
)

print(
    "RESULTADOS TUNED"
)

print(
    "=" * 110
)


print(
    display_df.to_string(
        index=False
    )
)


# ============================================================
# 24. MOSTRAR GANANCIA
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "GANANCIA RESPECTO AL BASELINE"
)

print(
    "=" * 100
)


print(
    gain_df.to_string(
        index=False
    )
)


# ============================================================
# 25. GRÁFICO
# ============================================================

plot_df = summary_df.copy()


candidate_order = list(
    CANDIDATES.keys()
)


baseline_means = []
baseline_stds = []

tuned_means = []
tuned_stds = []


for candidate in candidate_order:


    baseline_row = plot_df[

        (
            plot_df["candidate"]
            == candidate
        )

        &

        (
            plot_df["version"]
            == "BASELINE"
        )

    ].iloc[0]


    tuned_row = plot_df[

        (
            plot_df["candidate"]
            == candidate
        )

        &

        (
            plot_df["version"]
            == "TUNED"
        )

    ].iloc[0]


    baseline_means.append(
        baseline_row[
            "balanced_accuracy_mean"
        ]
    )


    baseline_stds.append(
        baseline_row[
            "balanced_accuracy_std"
        ]
    )


    tuned_means.append(
        tuned_row[
            "balanced_accuracy_mean"
        ]
    )


    tuned_stds.append(
        tuned_row[
            "balanced_accuracy_std"
        ]
    )


x = np.arange(
    len(
        candidate_order
    )
)


width = 0.35


plt.figure(
    figsize=(13, 6)
)


plt.bar(

    x - width / 2,

    baseline_means,

    width,

    yerr=baseline_stds,

    capsize=4,

    label="Baseline"

)


plt.bar(

    x + width / 2,

    tuned_means,

    width,

    yerr=tuned_stds,

    capsize=4,

    label="Tuned"

)


plt.axhline(

    y=0.5,

    linestyle="--"

)


plt.ylabel(
    "Balanced Accuracy"
)


plt.title(
    "TSK8 - Baseline vs Hyperparameter Tuning"
)


plt.xticks(

    x,

    candidate_order,

    rotation=25,

    ha="right"

)


plt.ylim(
    0,
    1
)


plt.legend()


plt.tight_layout()


plot_path = (
    OUTPUT_DIR
    / "baseline_vs_tuned.png"
)


plt.savefig(

    plot_path,

    dpi=300

)


plt.close()


# ============================================================
# 26. FINAL
# ============================================================

print(
    "\n"
    + "=" * 85
)

print(
    "HYPERPARAMETER TUNING FINALIZADO"
)

print(
    "=" * 85
)


print(
    "\nArchivos:"
)


print(
    summary_path
)

print(
    gain_path
)

print(
    outer_path
)

print(
    params_path
)

print(
    excel_path
)

print(
    plot_path
)