import os
import time
import numpy as np
import joblib
import warnings
# from sklearn.preprocessing import LabelEncoder

from utils import (
    load_json,
    save_json,
    OUTPUT_FOLDER
)

from sklearn.model_selection import (
    cross_val_score
)

# Regression
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

from sklearn.metrics import (

    r2_score,
    mean_absolute_error,
    root_mean_squared_error,

    accuracy_score,
    f1_score,
    roc_auc_score
)

from xgboost import (
    XGBRegressor,
    XGBClassifier
)

warnings.filterwarnings("ignore")


# OUTPUT_FOLDER = "outputs"

# PREPROCESS_FOLDER = os.path.join(
#     OUTPUT_FOLDER,
#     "preprocessing",
#     # "preprocessing_report.json"
# )

MODEL_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "models"
)
FEATURE_ENGINEERING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "feature_engineering"
)

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)

# loaders
def load_engineered_data():

    X_train = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_train_engineered.joblib"
        )
    )

    X_test = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_test_engineered.joblib"
        )
    )

    y_train = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_train.joblib"
        )
    )

    y_test = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_test.joblib"
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# model selection
def get_models(problem_type):

    if problem_type == "regression":

        return {

            "LinearRegression":
            LinearRegression(),

            "RandomForestRegressor":
            RandomForestRegressor(
                random_state=42
            ),

            "XGBRegressor":
            XGBRegressor(
                random_state=42,
                n_estimators=100
            )
        }

    return {

        "LogisticRegression":
        LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "RandomForestClassifier":
        RandomForestClassifier(
            random_state=42
        ),

        "XGBClassifier":
        XGBClassifier(
            random_state=42,
            n_estimators=100,
            eval_metric="mlogloss"
        )
    }


# cross-validation
def calculate_cv_score(
    model,
    X_train,
    y_train,
    problem_type
):

    scoring = (

        "r2"

        if problem_type
        == "regression"

        else

        "f1_weighted"
    )

    scores = cross_val_score(

        model,

        X_train,

        y_train,

        cv=5,

        scoring=scoring
    )

    return (

        round(scores.mean(), 4),

        round(scores.std(), 4)
    )



# regression-evaluation
def evaluate_regression(
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    return {

        "test_r2":
        round(
            r2_score(
                y_test,
                predictions
            ),
            4
        ),

        "mae":
        round(
            mean_absolute_error(
                y_test,
                predictions
            ),
            4
        ),

        "rmse":
        round(
            root_mean_squared_error(
                y_test,
                predictions
            ),
            4
        )
    }

# classification evaluation
def evaluate_classification(
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    results = {

        "accuracy":

        round(
            accuracy_score(
                y_test,
                predictions
            ),
            4
        ),

        "f1":

        round(
            f1_score(
                y_test,
                predictions,
                average="weighted"
            ),
            4
        )
    }

    try:

        probabilities = model.predict_proba(
            X_test
        )

        if len(np.unique(y_test)) == 2:

            results["roc_auc"] = round(
                roc_auc_score(
                    y_test,
                    probabilities[:, 1]
                ),
                4
            )

        else:

            results["roc_auc"] = round(
                roc_auc_score(
                    y_test,
                    probabilities,
                    multi_class="ovr"
                ),
                4
            )

    except Exception:

        results["roc_auc"] = None

    return results


# model training
def train_and_evaluate_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test,
    problem_type
    # target_logged
):

    results = {}
    trained_models = {}

    best_model = None

    best_score = float("-inf")

    best_model_name = None
    cv_metric = (
        "r2"
        if problem_type == "regression"
        else "f1_weighted"
    )

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        start_time = time.time()

        model.fit(
            X_train,
            y_train
        )

        training_time = round(
            time.time() - start_time,
            2
        )

        trained_models[
            model_name
        ] = model

        cv_mean, cv_std = (
            calculate_cv_score(
                model,
                X_train,
                y_train,
                problem_type
            )
        )

        if problem_type == "regression":

            metrics = (
                evaluate_regression(
                model,
                X_test,
                y_test
                # target_logged
                )
            )

            # selection_score = (
            #     metrics["test_r2"]
            # )

        else:

            metrics = (
                evaluate_classification(
                    model,
                    X_test,
                    y_test
                )
            )

            # selection_score = (
            #     metrics["f1"]
            # )

        selection_score = cv_mean

        results[model_name] = {

            "training_time_seconds":
            training_time,

            "cv_metric":
            cv_metric,

            "cv_mean":
            cv_mean,

            "cv_std":
            cv_std,

            # "selection_metric":
            # cv_mean,

            "selection_score":
            selection_score,

            **metrics
        }

        if selection_score > best_score:

            best_score = (
                selection_score
            )

            best_model = model

            best_model_name = (
                model_name
            )

    return (
        best_model,
        best_model_name,
        # best_score,
        results,
        trained_models
    )


def main():

    print(
        "\n=== MODEL TRAINING LAYER ===\n"
    )

    analysis = load_json(
        "dataset_analysis.json"
    )
    # preprocessing_report = load_json(
    #     "preprocessing/preprocessing_report.json"
    # )

    # target_logged = preprocessing_report.get(
    #     "target_log_transformed",
    #     False
    # )

    problem_type = analysis[
        "problem_type"
    ]

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = load_engineered_data()

    print(
        "Preprocessed data loaded "
        "successfully"
    )
    print(
        f"Training Features Shape: "
        f"{X_train.shape}"
    )

    print(
        f"Test Features Shape: "
        f"{X_test.shape}"
    )

    print(
        f"\nProblem Type: "
        f"{problem_type}"
    )

    # if problem_type == "classification":

    #     label_encoder = LabelEncoder()

    #     y_train = label_encoder.fit_transform(
    #         y_train
    #     )

    #     y_test = label_encoder.transform(
    #         y_test
    #     )

    models = get_models(
        problem_type
    )

    (
        best_model,
        best_model_name,
        # best_score,
        model_results,
        trained_models
    ) = train_and_evaluate_models(

        models,

        X_train,
        X_test,

        y_train,
        y_test,

        problem_type
        # target_logged
    )

    print("\n=== RESULTS ===\n")

    for model_name, metrics in (
        model_results.items()
    ):

        print(model_name)

        for key, value in (
            metrics.items()
        ):

            print(
                f"  {key}: {value}"
            )

        print()

    print(
        f"\nRecommended Model: "
        f"{best_model_name}"
    )

    # print(
    #     f"CV Score: "
    #     f"{model_results[best_model_name]['cv_mean']}"
    # )

    print(
        f"CV ({model_results[best_model_name]['cv_metric']}): "
        f"{model_results[best_model_name]['cv_mean']}"
    )

    while True:

        choice = input(
            "\nUse recommended model? "
            "(yes/no): "
        ).strip().lower()

        if choice in ["yes", "no"]:
            break

        print(
            "\nInvalid input."
            " Please enter yes or no."
        )

    selected_model_name = best_model_name
    selected_model = best_model

    if choice == "no":

        model_names = list(
            model_results.keys()
        )

        print(
            "\nAvailable Models:\n"
        )

        for idx, model_name in enumerate(
            model_names,
            start=1
        ):

            print(
                f"{idx}. {model_name}"
            )

        while True:

            try:

                selection = int(
                    input(
                        "\nSelect model number: "
                    )
                )

                if (
                    1 <= selection
                    <= len(model_names)
                ):

                    selected_model_name = (
                        model_names[
                            selection - 1
                        ]
                    )

                    selected_model = (
                        trained_models[
                            selected_model_name
                        ]
                    )

                    break

            except ValueError:
                print(
                    "\nPlease enter a number."
                )

                continue
            print(
                "\nInvalid selection."
            )

    joblib.dump(

        selected_model,

        os.path.join(
            MODEL_FOLDER,
            "selected_model.joblib"
        )
    )

    # if problem_type == "classification":

    #     joblib.dump(
    #         label_encoder,
    #         os.path.join(
    #             MODEL_FOLDER,
    #             "label_encoder.joblib"
    #         )
    #     )

    # label_encoder_path = os.path.join(
    #     MODEL_FOLDER,
    #     "label_encoder.joblib"
    # )

    # if problem_type == "classification":

    #     joblib.dump(
    #         label_encoder,
    #         label_encoder_path
    #     )

    # elif os.path.exists(
    #     label_encoder_path
    # ):

    #     os.remove(
    #         label_encoder_path
    #     )

    training_report = {

        "problem_type":
        problem_type,

        # "best_model":
        # best_model_name,

        # "best_model_score":
        # best_score,

        "recommended_model":
        best_model_name,

        "selected_model":
        selected_model_name,

        "recommended_model_cv_score":
        model_results[
            best_model_name
        ]["cv_mean"],

        "selection_criterion":
        "cv_mean",

        "cv_metric":
        model_results[
            best_model_name
        ]["cv_metric"],

        "all_models":
        model_results
    }

    save_json(

        training_report,

        os.path.join(
            "models",
            "training_report.json"
        ),

        verbose=False
    )

    # print(
    #     f"\nBest Model: "
    #     f"{best_model_name}"
    # )
    print(
        f"\nRecommended Model: "
        f"{best_model_name}"
    )

    print(
        f"Selected Model: "
        f"{selected_model_name}"
    )

    print(
        "\nTraining completed "
        "successfully"
    )


if __name__ == "__main__":
    main()