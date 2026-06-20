import os
import joblib
import numpy as np


from utils import (
    load_json,
    save_json,
    OUTPUT_FOLDER
)

from sklearn.feature_selection import (
    mutual_info_classif,
    mutual_info_regression
)


PREPROCESS_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "preprocessing"
)

FEATURE_ENGINEERING_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "feature_engineering"
)

os.makedirs(
    FEATURE_ENGINEERING_FOLDER,
    exist_ok=True
)


def load_preprocessed_data():

    X_train = joblib.load(
        os.path.join(
            PREPROCESS_FOLDER,
            "X_train.joblib"
        )
    )

    X_test = joblib.load(
        os.path.join(
            PREPROCESS_FOLDER,
            "X_test.joblib"
        )
    )

    y_train = joblib.load(
        os.path.join(
            PREPROCESS_FOLDER,
            "y_train.joblib"
        )
    )

    y_test = joblib.load(
        os.path.join(
            PREPROCESS_FOLDER,
            "y_test.joblib"
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


def calculate_mutual_information(
    X_train,
    y_train,
    problem_type
):

    if problem_type == "classification":

        scores = mutual_info_classif(
            X_train,
            y_train,
            random_state=42
        )

    else:

        scores = mutual_info_regression(
            X_train,
            y_train,
            random_state=42
        )

    return scores


def get_recommended_features(
    mi_scores
):

    selected_indices = []

    for idx, score in enumerate(
        mi_scores
    ):

        if score > 0:

            selected_indices.append(
                idx
            )

    if len(selected_indices) == 0:

        selected_indices = list(
            range(
                len(mi_scores)
            )
        )

        print(
            "\nNo informative features "
            "detected."
        )

        print(
            "Keeping all features."
        )

    return selected_indices


def main():

    print(
        "\n=== FEATURE ENGINEERING LAYER ===\n"
    )

    analysis = load_json(
        "dataset_analysis.json"
    )

    preprocessing_report = (
        load_json(
            os.path.join(
                "preprocessing",
                "preprocessing_report.json"
            )
        )
    )

    problem_type = analysis[
        "problem_type"
    ]

    feature_names = (
        preprocessing_report[
            "processed_feature_names"
        ]
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = load_preprocessed_data()

    print(
        "Preprocessed data loaded "
        "successfully"
    )

    print(
        f"\nProblem Type: "
        f"{problem_type}"
    )

    mi_scores = (
        calculate_mutual_information(
            X_train,
            y_train,
            problem_type
        )
    )

    selected_indices = (
        get_recommended_features(
            mi_scores
        )
    )

    selected_feature_names = [

        feature_names[idx]

        for idx in selected_indices
    ]

    removed_feature_names = [

        feature_names[idx]

        for idx in range(
            len(feature_names)
        )

        if idx not in selected_indices
    ]

    print(
        f"\nCurrent Features: "
        f"{len(feature_names)}"
    )

    print(
        f"Recommended Features: "
        f"{len(selected_indices)}"
    )

    features_removed=(
        len(feature_names) - len(selected_indices)
    )

    print(
        f"Features To Remove: "
        f"{features_removed}"
    )
    recommended_indices = get_recommended_features(mi_scores)
    if features_removed == 0:

        print(
            "\nNo feature selection required."
        )

        choice = "no"

    else:
        while True:

            choice = input(
                "\nApply recommended "
                "feature selection? "
                "(yes/no): "
            ).strip().lower()

            if choice in [
                "yes",
                "no"
            ]:
                break

            print(
                "\nInvalid input."
                " Please enter yes or no."
            )

    feature_selection_applied = (
        choice == "yes"
    )

    if feature_selection_applied:

        X_train_final = X_train[
            :,
            selected_indices
        ]

        X_test_final = X_test[
            :,
            selected_indices
        ]

        final_feature_names = (
            selected_feature_names
        )

    else:

        X_train_final = X_train

        X_test_final = X_test

        final_feature_names = (
            feature_names
        )

        selected_indices = list(
            range(
                len(feature_names)
            )
        )

    joblib.dump(

        X_train_final,

        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_train_engineered.joblib"
        )
    )

    joblib.dump(

        X_test_final,

        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "X_test_engineered.joblib"
        )
    )

    joblib.dump(

        y_train,

        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_train.joblib"
        )
    )

    joblib.dump(

        y_test,

        os.path.join(
            FEATURE_ENGINEERING_FOLDER,
            "y_test.joblib"
        )
    )

    mi_score_dict = {

        feature_names[idx]:
        round(
            float(score),
            6
        )

        for idx, score in enumerate(
            mi_scores
        )
    }

    report = {

        "problem_type":
        problem_type,

        "input_feature_count":
        len(feature_names),

        "recommended_feature_count":
        # len(
        #     get_recommended_features(
        #         mi_scores
        #     )
        # ),
        # len(selected_indices),
         len(recommended_indices),

        "removed_feature_count":
        len(feature_names)
        -
        len(
            # get_recommended_features(
            #     mi_scores
            # )
            selected_indices
        ),

        "feature_selection_applied":
        feature_selection_applied,

        "final_feature_count":
        len(
            final_feature_names
        ),

        "selected_feature_indices":
        selected_indices,

        "selected_feature_names":
        final_feature_names,

        "mutual_information_scores":
        mi_score_dict
    }

    save_json(

        report,

        os.path.join(
            "feature_engineering",
            "feature_engineering_report.json"
        ),

        verbose=False
    )

    print(
        "\nFeature engineering "
        "completed successfully"
    )

    print(
        f"\nFinal Feature Count: "
        f"{len(final_feature_names)}"
    )


if __name__ == "__main__":
    main()