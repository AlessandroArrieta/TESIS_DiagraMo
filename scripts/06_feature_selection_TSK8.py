from pathlib import Path
from functools import partial
from collections import Counter
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif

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

CORRELATION_THRESHOLD = 0.90

K_VALUES = [
    5,
    10,
    15,
    20,
    30,
]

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
    / "feature_selection"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. FILTRO DE CORRELACIÓN
# ============================================================

class SpearmanCorrelationFilter(
    BaseEstimator,
    TransformerMixin
):
    """
    Elimina features altamente correlacionadas.

    IMPORTANTE:
    fit() se ejecuta exclusivamente sobre TRAIN
    dentro del pipeline.

    Por lo tanto, el TEST no participa en la
    decisión de qué columnas conservar.
    """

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

            self.feature_names_in_ = (
                np.asarray(
                    X.columns,
                    dtype=object
                )
            )

        else:

            X = np.asarray(X)

            self.feature_names_in_ = (
                np.asarray(
                    [
                        f"x{i}"
                        for i
                        in range(
                            X.shape[1]
                        )
                    ],
                    dtype=object
                )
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
                upper_triangle[
                    column
                ] >= self.threshold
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


    def get_feature_names_out(
        self,
        input_features=None
    ):

        return np.asarray(
            self.keep_columns_,
            dtype=object
        )


# ============================================================
# 3. MUTUAL INFORMATION
# ============================================================

def mutual_information_score(
    X,
    y
):

    return mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE
    )


# ============================================================
# 4. CARGAR DATOS
# ============================================================

df = pd.read_csv(
    FEATURES_FILE
)


print("=" * 80)
print("FEATURE SELECTION - TSK8")
print("=" * 80)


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
    "\nFeatures iniciales:",
    X.shape[1]
)


# ============================================================
# 6. REDUNDANCIAS MATEMÁTICAS
# ============================================================

redundant_features = [

    "direction_resultant_length",
    "azimuth_resultant_length"

]


existing_redundant = [

    feature

    for feature
    in redundant_features

    if feature
    in X.columns

]


X = X.drop(
    columns=existing_redundant
)


print(
    "Redundancias determinísticas eliminadas:",
    existing_redundant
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
    "Features disponibles después de transformación:",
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
    "\nValores faltantes:",
    missing
)


print(
    "Valores infinitos:",
    infinite
)


if missing > 0:

    raise ValueError(
        "Existen NaN en X."
    )


if infinite > 0:

    raise ValueError(
        "Existen infinitos en X."
    )


# ============================================================
# 9. PESO XGBOOST
# ============================================================

n_class_0 = int(
    (y == 0).sum()
)

n_class_1 = int(
    (y == 1).sum()
)


SCALE_POS_WEIGHT = (
    n_class_0
    /
    n_class_1
)


# ============================================================
# 10. CONSTRUCTOR DE MODELOS
# ============================================================

def make_model(
    model_name
):

    if model_name == "Random Forest":

        return RandomForestClassifier(

            n_estimators=300,

            class_weight="balanced",

            random_state=RANDOM_STATE,

            n_jobs=1
        )


    if model_name == "SVM RBF":

        return SVC(

            kernel="rbf",

            C=1.0,

            gamma="scale",

            class_weight="balanced",

            probability=False,

            random_state=RANDOM_STATE
        )


    if model_name == "XGBoost":

        return XGBClassifier(

            n_estimators=100,

            max_depth=6,

            learning_rate=0.3,

            subsample=1.0,

            colsample_bytree=1.0,

            scale_pos_weight=SCALE_POS_WEIGHT,

            eval_metric="logloss",

            random_state=RANDOM_STATE,

            n_jobs=1
        )


    if model_name == "LightGBM":

        return LGBMClassifier(

            n_estimators=100,

            class_weight="balanced",

            random_state=RANDOM_STATE,

            n_jobs=1,

            verbosity=-1
        )


    raise ValueError(
        f"Modelo desconocido: {model_name}"
    )


MODEL_NAMES = [

    "Random Forest",
    "SVM RBF",
    "XGBoost",
    "LightGBM"

]


# ============================================================
# 11. CONSTRUIR PIPELINES
# ============================================================

def build_full_pipeline(
    model_name
):

    steps = []


    if model_name == "SVM RBF":

        steps.append(

            (
                "scaler",
                StandardScaler()
            )

        )


    steps.append(

        (
            "model",
            make_model(
                model_name
            )
        )

    )


    return Pipeline(
        steps
    )


def build_correlation_pipeline(
    model_name
):

    steps = [

        (
            "correlation_filter",
            SpearmanCorrelationFilter(
                threshold=(
                    CORRELATION_THRESHOLD
                )
            )
        )

    ]


    if model_name == "SVM RBF":

        steps.append(

            (
                "scaler",
                StandardScaler()
            )

        )


    steps.append(

        (
            "model",
            make_model(
                model_name
            )
        )

    )


    return Pipeline(
        steps
    )


def build_kbest_pipeline(
    model_name
):

    steps = [

        (
            "selector",
            SelectKBest(
                score_func=(
                    mutual_information_score
                )
            )
        )

    ]


    if model_name == "SVM RBF":

        steps.append(

            (
                "scaler",
                StandardScaler()
            )

        )


    steps.append(

        (
            "model",
            make_model(
                model_name
            )
        )

    )


    return Pipeline(
        steps
    )


# ============================================================
# 12. MÉTRICAS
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


    # --------------------------------------------------------
    # SCORE PARA ROC-AUC
    # --------------------------------------------------------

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
# 13. OUTER CROSS-VALIDATION
# ============================================================

#
# 5 folds × 3 repeticiones
#
# Esta etapa es exploratoria para feature selection.
#
# La evaluación final vendrá después con Nested CV
# junto al tuning.
#

outer_cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=3,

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
    "5 folds × 3 repeticiones"
)

print(
    "Total outer folds:",
    len(outer_splits)
)


print(
    "\nInner CV para elegir K:"
)

print(
    "4-Fold Stratified CV"
)


print(
    "\nK candidatos:",
    K_VALUES
)


# ============================================================
# 14. RESULTADOS
# ============================================================

results_rows = []

selection_rows = []


# ============================================================
# 15. EJECUCIÓN
# ============================================================

for model_name in MODEL_NAMES:


    print(
        "\n"
        + "=" * 80
    )

    print(
        f"MODELO: {model_name}"
    )

    print(
        "=" * 80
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
        # ESCENARIO A — FULL
        # ====================================================

        full_pipeline = (
            build_full_pipeline(
                model_name
            )
        )


        full_pipeline.fit(
            X_train,
            y_train
        )


        full_metrics = (
            calculate_metrics(

                full_pipeline,

                X_test,
                y_test
            )
        )


        results_rows.append({

            "model":
                model_name,

            "scenario":
                "FULL",

            "outer_fold":
                fold_number,

            "n_features":
                X_train.shape[1],

            "best_k":
                np.nan,

            **full_metrics

        })


        # ====================================================
        # ESCENARIO B — CORRELATION FILTER
        # ====================================================

        corr_pipeline = (
            build_correlation_pipeline(
                model_name
            )
        )


        corr_pipeline.fit(
            X_train,
            y_train
        )


        corr_metrics = (
            calculate_metrics(

                corr_pipeline,

                X_test,
                y_test
            )
        )


        corr_selector = (
            corr_pipeline
            .named_steps[
                "correlation_filter"
            ]
        )


        corr_features = list(
            corr_selector
            .get_feature_names_out()
        )


        results_rows.append({

            "model":
                model_name,

            "scenario":
                "CORR_0.90",

            "outer_fold":
                fold_number,

            "n_features":
                len(
                    corr_features
                ),

            "best_k":
                np.nan,

            **corr_metrics

        })


        selection_rows.append({

            "model":
                model_name,

            "scenario":
                "CORR_0.90",

            "outer_fold":
                fold_number,

            "n_features":
                len(
                    corr_features
                ),

            "best_k":
                np.nan,

            "selected_features":
                "|".join(
                    corr_features
                )

        })


        # ====================================================
        # ESCENARIO C — KBEST
        # ====================================================

        kbest_pipeline = (
            build_kbest_pipeline(
                model_name
            )
        )


        inner_cv = StratifiedKFold(

            n_splits=4,

            shuffle=True,

            random_state=(
                RANDOM_STATE
                +
                fold_number
            )
        )


        search = GridSearchCV(

            estimator=kbest_pipeline,

            param_grid={

                "selector__k":
                    K_VALUES

            },

            scoring=(
                "balanced_accuracy"
            ),

            cv=inner_cv,

            n_jobs=-1,

            refit=True
        )


        search.fit(
            X_train,
            y_train
        )


        best_pipeline = (
            search.best_estimator_
        )


        best_k = (
            search.best_params_[
                "selector__k"
            ]
        )


        kbest_metrics = (
            calculate_metrics(

                best_pipeline,

                X_test,
                y_test
            )
        )


        selector = (
            best_pipeline
            .named_steps[
                "selector"
            ]
        )


        selected_mask = (
            selector
            .get_support()
        )


        selected_features = (

            X.columns[
                selected_mask
            ]
            .tolist()

        )


        results_rows.append({

            "model":
                model_name,

            "scenario":
                "KBEST_MI",

            "outer_fold":
                fold_number,

            "n_features":
                len(
                    selected_features
                ),

            "best_k":
                best_k,

            **kbest_metrics

        })


        selection_rows.append({

            "model":
                model_name,

            "scenario":
                "KBEST_MI",

            "outer_fold":
                fold_number,

            "n_features":
                len(
                    selected_features
                ),

            "best_k":
                best_k,

            "selected_features":
                "|".join(
                    selected_features
                )

        })


        print(

            f"FULL BA="
            f"{full_metrics['balanced_accuracy']:.3f}"
            f" | CORR BA="
            f"{corr_metrics['balanced_accuracy']:.3f}"
            f" | KBEST BA="
            f"{kbest_metrics['balanced_accuracy']:.3f}"
            f" | K={best_k}"

        )


# ============================================================
# 16. DATAFRAMES
# ============================================================

results_df = pd.DataFrame(
    results_rows
)


selection_df = pd.DataFrame(
    selection_rows
)


# ============================================================
# 17. RESUMEN POR MODELO Y ESCENARIO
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
    model,
    scenario

), subset in results_df.groupby(
    [
        "model",
        "scenario"
    ]
):


    row = {

        "model":
            model,

        "scenario":
            scenario,

        "n_outer_folds":
            len(
                subset
            ),

        "mean_n_features":
            subset[
                "n_features"
            ].mean()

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


summary_df = (
    summary_df
    .sort_values(
        [
            "balanced_accuracy_mean",
            "roc_auc_mean"
        ],
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 18. FRECUENCIA DE K
# ============================================================

kbest_selections = selection_df[

    selection_df[
        "scenario"
    ] == "KBEST_MI"

].copy()


k_frequency = (

    kbest_selections

    .groupby(
        [
            "model",
            "best_k"
        ]
    )

    .size()

    .reset_index(
        name="times_selected"
    )

)


k_frequency[
    "selection_percent"
] = (

    k_frequency[
        "times_selected"
    ]
    /
    len(
        outer_splits
    )
    *
    100

)


# ============================================================
# 19. FRECUENCIA DE FEATURES
# ============================================================

feature_frequency_rows = []


for (
    model,
    scenario

), subset in selection_df.groupby(
    [
        "model",
        "scenario"
    ]
):


    counter = Counter()


    for feature_string in subset[
        "selected_features"
    ]:

        features = (
            str(
                feature_string
            )
            .split("|")
        )

        counter.update(
            features
        )


    n_folds = len(
        subset
    )


    for feature, count in counter.items():

        feature_frequency_rows.append({

            "model":
                model,

            "scenario":
                scenario,

            "feature":
                feature,

            "times_selected":
                count,

            "total_outer_folds":
                n_folds,

            "selection_percent":
                (
                    count
                    /
                    n_folds
                    *
                    100
                )

        })


feature_frequency_df = (
    pd.DataFrame(
        feature_frequency_rows
    )
)


if not feature_frequency_df.empty:

    feature_frequency_df = (

        feature_frequency_df
        .sort_values(

            [
                "model",
                "scenario",
                "selection_percent"
            ],

            ascending=[
                True,
                True,
                False
            ]
        )

    )


# ============================================================
# 20. GUARDAR
# ============================================================

results_path = (

    OUTPUT_DIR
    / "feature_selection_outer_folds.csv"

)


summary_path = (

    OUTPUT_DIR
    / "feature_selection_summary.csv"

)


selection_path = (

    OUTPUT_DIR
    / "selected_features_by_fold.csv"

)


frequency_path = (

    OUTPUT_DIR
    / "feature_selection_frequency.csv"

)


k_path = (

    OUTPUT_DIR
    / "kbest_k_frequency.csv"

)


results_df.to_csv(

    results_path,

    index=False,

    encoding="utf-8-sig"
)


summary_df.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"
)


selection_df.to_csv(

    selection_path,

    index=False,

    encoding="utf-8-sig"
)


feature_frequency_df.to_csv(

    frequency_path,

    index=False,

    encoding="utf-8-sig"
)


k_frequency.to_csv(

    k_path,

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 21. EXCEL
# ============================================================

excel_path = (

    OUTPUT_DIR
    / "feature_selection_results.xlsx"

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


    results_df.to_excel(

        writer,

        sheet_name="Outer_Folds",

        index=False
    )


    k_frequency.to_excel(

        writer,

        sheet_name="K_Frequency",

        index=False
    )


    feature_frequency_df.to_excel(

        writer,

        sheet_name="Feature_Frequency",

        index=False
    )


    selection_df.to_excel(

        writer,

        sheet_name="Selected_By_Fold",

        index=False
    )


# ============================================================
# 22. RESUMEN PARA CONSOLA
# ============================================================

display_rows = []


for _, row in summary_df.iterrows():

    display_rows.append({

        "Model":
            row["model"],

        "Scenario":
            row["scenario"],

        "N Features":
            f"{row['mean_n_features']:.1f}",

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
    + "=" * 120
)

print(
    "RESUMEN FEATURE SELECTION"
)

print(
    "=" * 120
)


print(

    display_df
    .to_string(
        index=False
    )

)


# ============================================================
# 23. K MÁS ELEGIDOS
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FRECUENCIA DE K - KBEST"
)

print(
    "=" * 80
)


print(

    k_frequency
    .to_string(
        index=False
    )

)


# ============================================================
# 24. TOP FEATURES KBEST
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "TOP FEATURES MÁS SELECCIONADAS POR KBEST"
)

print(
    "=" * 80
)


for model_name in MODEL_NAMES:


    subset = feature_frequency_df[

        (
            feature_frequency_df[
                "model"
            ]
            == model_name
        )
        &
        (
            feature_frequency_df[
                "scenario"
            ]
            == "KBEST_MI"
        )

    ].head(10)


    print(
        f"\n{model_name}:"
    )


    if len(subset) == 0:

        print(
            "Sin resultados."
        )

    else:

        print(

            subset[
                [
                    "feature",
                    "times_selected",
                    "selection_percent"
                ]
            ]
            .to_string(
                index=False
            )

        )


# ============================================================
# 25. GRÁFICO
# ============================================================

plot_df = summary_df.copy()


plot_df[
    "label"
] = (

    plot_df["model"]
    +
    "\n"
    +
    plot_df["scenario"]

)


plt.figure(
    figsize=(13, 6)
)


plt.bar(

    plot_df["label"],

    plot_df[
        "balanced_accuracy_mean"
    ],

    yerr=plot_df[
        "balanced_accuracy_std"
    ],

    capsize=4
)


plt.axhline(

    y=0.5,

    linestyle="--"
)


plt.ylabel(
    "Balanced Accuracy"
)


plt.title(
    "TSK8 - Comparación de estrategias de features"
)


plt.ylim(
    0,
    1
)


plt.xticks(
    rotation=45,
    ha="right"
)


plt.tight_layout()


plot_path = (

    OUTPUT_DIR
    / "feature_selection_balanced_accuracy.png"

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
    + "=" * 80
)

print(
    "FEATURE SELECTION FINALIZADO"
)

print(
    "=" * 80
)


print(
    "\nArchivos generados:"
)


print(
    summary_path
)

print(
    results_path
)

print(
    selection_path
)

print(
    frequency_path
)

print(
    k_path
)

print(
    excel_path
)

print(
    plot_path
)