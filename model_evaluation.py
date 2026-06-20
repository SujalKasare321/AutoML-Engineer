import os
# import shutil
import joblib
import warnings
import numpy as np
import matplotlib.pyplot as plt

from utils import (
    load_json,
    save_json,
    OUTPUT_FOLDER
)

from sklearn.metrics import (

    # Regression
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,

    # Classification
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore")


# =========================
# FOLDERS
# =========================


MODEL_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "models"
)


TUNING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "hyperparameter_tuning"
)


FEATURE_ENGINEERING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "feature_engineering"
)


EVALUATION_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "evaluation"
)


FINAL_MODEL_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "final_model"
)

PREPROCESS_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "preprocessing"
)


os.makedirs(
    EVALUATION_FOLDER,
    exist_ok=True
)


os.makedirs(
    FINAL_MODEL_FOLDER,
    exist_ok=True
)

# label_encoder_path = os.path.join(
#     MODEL_FOLDER,
#     "label_encoder.joblib"
# )

# if os.path.exists(label_encoder_path):

#     joblib.copy


# =========================
# CLEAN EVALUATION FOLDER
# =========================

def clean_evaluation_folder():

    if not os.path.exists(
        EVALUATION_FOLDER
    ):
        return

    for file in os.listdir(
        EVALUATION_FOLDER
    ):

        file_path = os.path.join(
            EVALUATION_FOLDER,
            file
        )

        if file.endswith(".png"):

            try:
                os.remove(file_path)

            except Exception:
                pass


# =========================
# LOAD ARTIFACTS
# =========================

def load_artifacts():

    training_report = load_json(
        "models/training_report.json"
    )


    tuning_report = load_json(
        "hyperparameter_tuning/tuning_report.json"
    )


    baseline_model = joblib.load(
        os.path.join(
            MODEL_FOLDER,
            "selected_model.joblib"
        )
    )


    tuned_model = joblib.load(
        os.path.join(
            TUNING_FOLDER,
            "selected_tuned_model.joblib"
        )
    )


    X_test = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_test_engineered.joblib"
        )
    )


    y_test = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_test.joblib"
        )
    )


    return (

        training_report,

        tuning_report,

        baseline_model,

        tuned_model,

        X_test,

        y_test
    )


# =========================
# REGRESSION PLOTS
# =========================

def save_actual_vs_predicted_plot(
    y_test,
    y_pred,
    prefix
):

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.5
    )

    plt.xlabel(
        "Actual Values"
    )

    plt.ylabel(
        "Predicted Values"
    )

    plt.title(
        "Actual vs Predicted"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            EVALUATION_FOLDER,
            f"{prefix}_actual_vs_predicted.png"
        )
    )

    plt.close()


def save_residual_plot(
    y_test,
    y_pred,
    prefix
):

    residuals = y_test - y_pred

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.5
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel(
        "Predicted Values"
    )

    plt.ylabel(
        "Residuals"
    )

    plt.title(
        "Residual Plot"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            EVALUATION_FOLDER,
            f"{prefix}_residual_plot.png"
        )
    )

    plt.close()


# =========================
# CLASSIFICATION PLOTS
# =========================

def save_confusion_matrix_plot(
    y_test,
    y_pred,
    prefix
):

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            EVALUATION_FOLDER,
            f"{prefix}_confusion_matrix.png"
        )
    )

    plt.close()


def save_roc_curve_plot(
    model,
    X_test,
    y_test,
    prefix
):

    if len(
        np.unique(y_test)
    ) != 2:

        return None

    if not hasattr(
        model,
        "predict_proba"
    ):
        return None

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            EVALUATION_FOLDER,
            f"{prefix}_roc_curve.png"
        )
    )

    plt.close()


# =========================
# REGRESSION EVALUATION
# =========================

def evaluate_regression(
    model,
    X_test,
    y_test,
    model_name,
    prefix
):

    y_pred = model.predict(
        X_test
    )

    report = {

        "problem_type":
        "regression",

        "model_name":
        model_name,

        "r2":
        round(
            float(
                r2_score(
                    y_test,
                    y_pred
                )
            ),
            4
        ),

        "mae":
        round(
            float(
                mean_absolute_error(
                    y_test,
                    y_pred
                )
            ),
            4
        ),

        "rmse":
        round(
            float(
                root_mean_squared_error(
                    y_test,
                    y_pred
                )
            ),
            4
        )
    }

    save_actual_vs_predicted_plot(
        y_test,
        y_pred,
        prefix
    )

    save_residual_plot(
        y_test,
        y_pred,
        prefix
    )

    return report


# =========================
# CLASSIFICATION EVALUATION
# =========================

def evaluate_classification(
    model,
    X_test,
    y_test,
    model_name,
    prefix
):

    y_pred = model.predict(
        X_test
    )

    report = {

        "problem_type":
        "classification",

        "model_name":
        model_name,

        "accuracy":
        round(
            float(
                accuracy_score(
                    y_test,
                    y_pred
                )
            ),
            4
        ),

        "precision":
        round(
            float(
                precision_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            4
        ),

        "recall":
        round(
            float(
                recall_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            4
        ),

        "f1":
        round(
            float(
                f1_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            4
        )
    }

    if (
        len(np.unique(y_test)) == 2
        and hasattr(
            model,
            "predict_proba"
        )
    ):

        y_prob = model.predict_proba(
            X_test
        )[:, 1]

        report["roc_auc"] = round(
            float(
                roc_auc_score(
                    y_test,
                    y_prob
                )
            ),
            4
        )

        save_roc_curve_plot(
            model,
            X_test,
            y_test,
            prefix
        )

    save_confusion_matrix_plot(
        y_test,
        y_pred,
        prefix
    )

    return report

def get_recommended_model(
    baseline_report,
    tuned_report,
    problem_type
):

    if problem_type == "regression":

        if tuned_report["r2"] > baseline_report["r2"]:
            return "tuned"

    else:

        if tuned_report["f1"] > baseline_report["f1"]:
            return "tuned"

    return "baseline"


# =========================
# MAIN
# =========================

def main():

    print(
        "\n=== MODEL EVALUATION LAYER ==="
    )

    clean_evaluation_folder()

    (
        training_report,
        tuning_report,
        baseline_model,
        tuned_model,
        X_test,
        y_test
    ) = load_artifacts()

    print(
        "\nModels loaded successfully"
    )

    print(
        f"\nBaseline Model: "
        f"{training_report['selected_model']}"
    )

    print(
        f"Tuned Model: "
        f"{tuning_report['selected_tuned_model']}"
    )

    print(
        f"Problem Type: "
        f"{training_report['problem_type']}"
    )

    if (
        training_report["problem_type"]
        == "regression"
    ):

        baseline_report = (
            evaluate_regression(
                baseline_model,
                X_test,
                y_test,
                training_report[
                    "selected_model"
                ],
                "baseline"
            )
        )


        tuned_report = (
            evaluate_regression(
                tuned_model,
                X_test,
                y_test,
                tuning_report[
                    "selected_tuned_model"
                ],
                "tuned"
            )
        )


    else:

        baseline_report = (
            evaluate_classification(
                baseline_model,
                X_test,
                y_test,
                training_report[
                    "selected_model"
                ],
                "baseline"
            )
        )


        tuned_report = (
            evaluate_classification(
                tuned_model,
                X_test,
                y_test,
                tuning_report[
                    "selected_tuned_model"
                ],
                "tuned"
            )
        )

    comparison_report = {

        "problem_type":
        training_report[
            "problem_type"
        ],
        

        "baseline_model":
        baseline_report,

        "tuned_model":
        tuned_report
    }

    save_json(
        comparison_report,
        "evaluation/comparison_report.json"
    )

    print(
        "\n=== MODEL COMPARISON ===\n"
    )

    print("Baseline Model\n")

    for key, value in baseline_report.items():

        print(
            f"{key}: {value}"
        )


    print(
        "\nTuned Model\n"
    )

    for key, value in tuned_report.items():

        print(
            f"{key}: {value}"
        )

    recommended_choice = get_recommended_model(
        baseline_report,
        tuned_report,
        training_report["problem_type"]
    )

    print(
        f"\nRecommended Final Model: {recommended_choice.title()} Model"
    )

    while True:

        choice = input(
            "\nChoose final model (baseline/tuned): "
        ).strip().lower()

        if choice in [
            "baseline",
            "tuned"
        ]:
            break

        print(
            "Invalid input. Please enter baseline or tuned."
        )


    if choice == "tuned":

        final_model = tuned_model

        final_model_name = tuning_report[
            "selected_tuned_model"
        ]

    else:

        final_model = baseline_model

        final_model_name = training_report[
            "selected_model"
        ]

    joblib.dump(

        final_model,

        os.path.join(
            FINAL_MODEL_FOLDER,
            "final_model.joblib"
        )
    )
    label_encoder_source = os.path.join(
        PREPROCESS_FOLDER,
        "label_encoder.joblib"
    )

    label_encoder_destination = os.path.join(
        FINAL_MODEL_FOLDER,
        "label_encoder.joblib"
    )
    if training_report["problem_type"] == "classification":

        if os.path.exists(
            label_encoder_source
        ):

            joblib.dump(
                joblib.load(label_encoder_source),
                label_encoder_destination
            )
    else:

        if os.path.exists(
            label_encoder_destination
        ):

            os.remove(
                label_encoder_destination
            )

    final_model_report = {

        "problem_type":
        training_report[
            "problem_type"
        ],
        "recommended_final_model": recommended_choice,

        "final_model":
        final_model_name,

        # "source":
        # (
        #     "tuned"
        #     if choice == "yes"
        #     else "baseline"
        # )
        "model_type":
        choice
    }


    save_json(

        final_model_report,

        "final_model/final_model_report.json"
    )

    print(
        "\nFinal model saved successfully"
    )

    print(
        f"Selected Final Model: "
        f"{final_model_name}"
    )

    print(
        f"Files saved inside: "
        f"{FINAL_MODEL_FOLDER}"
    )
    print(
        "\nEvaluation completed successfully"
    )

    print(
        f"\nFiles saved inside: "
        f"{EVALUATION_FOLDER}"
    )


if __name__ == "__main__":

    main()