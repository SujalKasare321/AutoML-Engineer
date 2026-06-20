import os
import time
import joblib
import warnings

from utils import (
    load_json,
    save_json,
    OUTPUT_FOLDER
)

from sklearn.model_selection import (
    RandomizedSearchCV
)


# Regression models
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)


# XGBoost models
from xgboost import (
    XGBRegressor,
    XGBClassifier
)


warnings.filterwarnings("ignore")


# =========================
# FOLDERS
# =========================


FEATURE_ENGINEERING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "feature_engineering"
)


# MODEL_FOLDER = os.path.join(
#     OUTPUT_FOLDER,
#     "models"
# )


TUNING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "hyperparameter_tuning"
)


os.makedirs(
    TUNING_FOLDER,
    exist_ok=True
)


# =========================
# LOAD DATA
# =========================


def load_engineered_data():

    X_train = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_train_engineered.joblib"
        )
    )


    y_train = joblib.load(
        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_train.joblib"
        )
    )


    return (
        X_train,
        y_train
    )


# =========================
# LOAD TRAINING REPORT
# =========================


def load_training_report():

    return load_json(
        "models/training_report.json"
    )

# =========================
# MODELS AND PARAMETERS
# =========================


def get_models_and_parameters(
    problem_type
):

    if problem_type == "regression":

        models = {

            "LinearRegression":
            LinearRegression(),

            "RandomForestRegressor":
            RandomForestRegressor(
                random_state=42
            ),

            "XGBRegressor":
            XGBRegressor(
                random_state=42
            )
        }


        parameters = {


            "LinearRegression": {

                "fit_intercept":
                [True, False]

            },


            "RandomForestRegressor": {

                "n_estimators":
                [100, 200, 300, 500],

                "max_depth":
                [None, 10, 20, 30, 50],

                "min_samples_split":
                [2, 5, 10],

                "min_samples_leaf":
                [1, 2, 4]

            },


            "XGBRegressor": {

                "n_estimators":
                [100, 200, 300, 500],

                "max_depth":
                [3, 5, 7, 10],

                "learning_rate":
                [0.01, 0.05, 0.1, 0.2],

                "subsample":
                [0.6, 0.8, 1.0],

                "colsample_bytree":
                [0.6, 0.8, 1.0]

            }
        }


    else:

        models = {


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
                eval_metric="mlogloss"
            )
        }


        parameters = {


            "LogisticRegression": {

                "C":
                [0.001, 0.01, 0.1, 1, 10, 100]

            },


            "RandomForestClassifier": {

                "n_estimators":
                [100, 200, 300, 500],

                "max_depth":
                [None, 10, 20, 30, 50],

                "min_samples_split":
                [2, 5, 10],

                "min_samples_leaf":
                [1, 2, 4]

            },


            "XGBClassifier": {

                "n_estimators":
                [100, 200, 300, 500],

                "max_depth":
                [3, 5, 7, 10],

                "learning_rate":
                [0.01, 0.05, 0.1, 0.2],

                "subsample":
                [0.6, 0.8, 1.0],

                "colsample_bytree":
                [0.6, 0.8, 1.0]

            }

        }


    return (
        models,
        parameters
    )

# =========================
# HYPERPARAMETER TUNING
# =========================


def tune_models(
    models,
    parameters,
    X_train,
    y_train,
    problem_type
):

    tuned_models = {}

    tuning_results = {}


    scoring = (

        "r2"

        if problem_type == "regression"

        else

        "f1_weighted"
    )


    for model_name, model in models.items():

        print(
            f"\nTuning {model_name}..."
        )


        start_time = time.time()


        search = RandomizedSearchCV(

            estimator=model,

            param_distributions=parameters[
                model_name
            ],

            n_iter=20,

            cv=5,

            scoring=scoring,

            random_state=42,

            n_jobs=-1

        )


        search.fit(
            X_train,
            y_train
        )


        elapsed_time = round(
            time.time() - start_time,
            2
        )


        tuned_models[
            model_name
        ] = search.best_estimator_


        tuning_results[
            model_name
        ] = {


            "tuning_time_seconds":
            elapsed_time,


            "cv_metric":
            scoring,


            "best_cv_score":
            round(
                search.best_score_,
                4
            ),


            "best_parameters":
            search.best_params_

        }


        print(
            f"Best CV Score: "
            f"{round(search.best_score_, 4)}"
        )


    return (

        tuned_models,

        tuning_results

    )

# =========================
# SELECT TUNED MODEL
# =========================


def select_tuned_model(
    tuned_models,
    tuning_results
):

    best_model_name = max(

        tuning_results,

        key=lambda model:
        tuning_results[model][
            "best_cv_score"
        ]
    )


    print(
        "\n=== TUNING RESULTS ===\n"
    )


    for model_name, results in (
        tuning_results.items()
    ):

        print(model_name)

        for key, value in (
            results.items()
        ):

            print(
                f"  {key}: {value}"
            )

        print()


    print(
        f"Recommended Tuned Model: "
        f"{best_model_name}"
    )


    while True:

        choice = input(
            "\nUse recommended tuned model? (yes/no): "
        ).strip().lower()


        if choice in [
            "yes",
            "no"
        ]:

            break


        print(
            "Invalid input. Please enter yes or no."
        )


    selected_model_name = (
        best_model_name
    )


    if choice == "no":

        model_names = list(
            tuned_models.keys()
        )


        print(
            "\nAvailable Tuned Models:\n"
        )


        for idx, name in enumerate(
            model_names,
            start=1
        ):

            print(
                f"{idx}. {name}"
            )


        while True:

            try:

                selection = int(
                    input(
                        "\nSelect model number: "
                    )
                )


                if (
                    1 <= selection <= len(model_names)
                ):

                    selected_model_name = (
                        model_names[
                            selection - 1
                        ]
                    )

                    break


                print(
                    "Invalid selection."
                )


            except ValueError:

                print(
                    "Please enter a number."
                )


    return (
        selected_model_name,
        tuned_models[
            selected_model_name
        ],
        best_model_name
    )

# =========================
# SAVE TUNED MODEL
# =========================


def save_tuned_model(
    model,
    model_name,
    tuning_results,
    recommended_model
):

    joblib.dump(

        model,

        os.path.join(
            TUNING_FOLDER,
            "selected_tuned_model.joblib"
        )
    )


    report = {

        "recommended_tuned_model":
        recommended_model,


        "selected_tuned_model":
        model_name,


        "recommended_tuned_cv_score":
        tuning_results[
            recommended_model
        ]["best_cv_score"],


        "all_tuned_models":
        tuning_results

    }


    save_json(

        report,

        os.path.join(
            "hyperparameter_tuning",
            "tuning_report.json"
        ),

        verbose=False

    )


    print(
        "\nTuned model saved successfully."
    )
# =========================
# MAIN
# =========================


def main():

    print(
        "\n=== HYPERPARAMETER TUNING LAYER ===\n"
    )

    training_report = load_training_report()

    X_train, y_train = load_engineered_data()
    # (
    #     training_report,
    #     X_train,
    #     y_train
    # ) = load_artifacts()


    problem_type = training_report[
        "problem_type"
    ]


    print(
        "Artifacts loaded successfully"
    )


    print(
        f"\nProblem Type: "
        f"{problem_type}"
    )


    print(
        f"Training Feature Shape: "
        f"{X_train.shape}"
    )


    print(
        "\nGenerating tuning search spaces..."
    )


    models,parameters = get_models_and_parameters(
        problem_type
    )


    print(
        "\nStarting hyperparameter tuning..."
    )


    (
        tuned_models,
        tuning_results
    ) = tune_models(

        models,
        parameters,

        X_train,

        y_train,

        problem_type
    )


    (
        selected_model_name,
        selected_model,
        recommended_model
    ) = select_tuned_model(

        tuned_models,

        tuning_results
    )


    save_tuned_model(

        selected_model,

        selected_model_name,

        tuning_results,

        recommended_model
    )


    print(
        f"\nRecommended Tuned Model: "
        f"{recommended_model}"
    )


    print(
        f"Selected Tuned Model: "
        f"{selected_model_name}"
    )


    print(
        "\nHyperparameter tuning completed successfully"
    )


if __name__ == "__main__":

    main()