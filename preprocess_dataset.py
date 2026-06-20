import os
import joblib
import numpy as np
import pandas as pd

from utils import (
    load_dataset,
    load_json,
    save_json
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


OUTPUT_FOLDER = "outputs"

PREPROCESS_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "preprocessing"
)

os.makedirs(PREPROCESS_FOLDER, exist_ok=True)


def detect_skewness(df):

    skewness_report = {}

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns


    for col in numerical_columns:

        # Skip low-cardinality numerical features
        if df[col].nunique() <= 15:
            continue


        skew_value = round(
            df[col].skew(),
            2
        )

        abs_skew = abs(skew_value)


        # Severity
        if abs_skew <= 0.5:

            severity = "low"

        elif abs_skew <= 1:

            severity = "moderate"

        else:

            severity = "high"


        # Distribution type
        if skew_value > 0:

            distribution = "right_skewed"

        elif skew_value < 0:

            distribution = "left_skewed"

        else:

            distribution = "symmetric"


        recommendation = None

        if abs_skew > 1:

            recommendation = "log_transform"


        skewness_report[col] = {

            "skewness": skew_value,

            "severity": severity,

            "distribution": distribution,

            "recommendation": recommendation
        }


    return skewness_report

def remove_constant_columns(df):

    removed_columns = []

    for col in df.columns:

        if df[col].nunique(dropna=False) <= 1:

            removed_columns.append(col)

    df = df.drop(
        columns=removed_columns,
        errors="ignore"
    )

    return df, removed_columns


def process_date_columns(
    df,
    datetime_columns
):

    processed_columns = []

    for col in datetime_columns:

        if col not in df.columns:
            continue

        try:

            converted = pd.to_datetime(
                df[col],
                errors="coerce"
            )

            df[f"{col}_year"] = (
                converted.dt.year
            )

            df[f"{col}_month"] = (
                converted.dt.month
            )

            df[f"{col}_day"] = (
                converted.dt.day
            )

            df[f"{col}_dayofweek"] = (
                converted.dt.dayofweek
            )

            df[f"{col}_is_weekend"] = (
                converted.dt.dayofweek >= 5
            ).astype(int)

            df[f"{col}_hour"] = (
                converted.dt.hour
            )
            df[f"{col}_minute"] = converted.dt.minute

            df[f"{col}_second"] = converted.dt.second

            df.drop(
                columns=[col],
                inplace=True
            )

            processed_columns.append(col)

        except Exception:

            pass

    return (
        df,
        processed_columns
    )


def remove_high_cardinality_columns(
    X_train,
    X_test,
    threshold=0.75
):

    removed_columns = []

    categorical_columns = X_train.select_dtypes(
        include=["object", "string"]
    ).columns

    total_rows = len(X_train)

    for col in categorical_columns:

        unique_ratio = (
            X_train[col].nunique()
            / total_rows
        )

        if (
            unique_ratio > threshold
            and X_train[col].nunique() > 100
        ):

            removed_columns.append(col)


    X_train = X_train.drop(
        columns=removed_columns,
        errors="ignore"
    )

    X_test = X_test.drop(
        columns=removed_columns,
        errors="ignore"
    )


    return (
        X_train,
        X_test,
        removed_columns
    )


def handle_outliers(
    X_train,
    X_test,
    y_train,
    y_test
):

    # Learn threshold from training target
    Q1 = y_train.quantile(0.25)

    Q3 = y_train.quantile(0.75)

    IQR = Q3 - Q1


    lower_limit = (
        Q1 - 1.5 * IQR
    )

    upper_limit = (
        Q3 + 1.5 * IQR
    )


    # Store original counts
    original_train_rows = len(X_train)

    original_test_rows = len(X_test)


    # Apply same limits to train
    train_mask = (
        (y_train >= lower_limit)
        &
        (y_train <= upper_limit)
    )

    X_train = X_train[train_mask]

    y_train = y_train[train_mask]


    # Apply same limits to test
    test_mask = (
        (y_test >= lower_limit)
        &
        (y_test <= upper_limit)
    )

    X_test = X_test[test_mask]

    y_test = y_test[test_mask]


    train_removed = (
        original_train_rows - len(X_train)
    )

    test_removed = (
        original_test_rows - len(X_test)
    )


    return (
        X_train,
        X_test,
        y_train,
        y_test,
        lower_limit,
        upper_limit,
        train_removed,
        test_removed
    )

def apply_log_transformations(
    X_train,
    X_test,
    skewness_report
):

    transformed_columns = []

    skipped_columns = []


    for col, info in skewness_report.items():

        if (
            info["recommendation"]
            == "log_transform"
        ):

            # Check training data only
            if (X_train[col] < 0).any() or (X_test[col] < 0).any():

                skipped_columns.append(col)

                continue


            X_train[col] = np.log1p(
                X_train[col]
            )

            X_test[col] = np.log1p(
                X_test[col]
            )

            transformed_columns.append(col)


    return (
        X_train,
        X_test,
        transformed_columns,
        skipped_columns
    )


def remove_high_missing_columns(
    df,
    target_column,
    threshold=50
):

    missing_percentage = (
        df.isnull().sum() / len(df)
    ) * 100

    removed_columns = [

        col

        for col in df.columns

        if (
            col != target_column
            and
            missing_percentage[col] > threshold
        )
    ]

    df = df.drop(
        columns=removed_columns,
        errors="ignore"
    )

    return (
        df,
        removed_columns
    )

# def apply_target_log_transformation(
#     y_train,
#     y_test
# ):

#     y_train = np.log1p(y_train)

#     y_test = np.log1p(y_test)

#     return y_train, y_test


def split_features_target(
    df,
    target_column
):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y

def build_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "string", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])
    preprocessor = ColumnTransformer([
        (
            "num",
            numerical_pipeline,
            numerical_columns
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_columns
        )
    ])

    return preprocessor


def main():
    print("\n=== PREPROCESSING LAYER ===\n")
    analysis = load_json(
    "dataset_analysis.json"
    )

    dataset_summary = load_json(
    "dataset_summary.json"
    )
    datetime_columns =  (
    dataset_summary[
        "datetime_columns"
        ]
    )
    print("Analysis loaded successfully")
    target_column = analysis[
        "target_column"
    ]
    while True:

        file_name = input(
            "\nEnter dataset CSV filename: "
        )
        try:
            df = load_dataset(file_name)
            original_feature_count=df.shape[1]
            (
                df,
                processed_date_columns
            ) = process_date_columns(df,datetime_columns)
            (
                df,
                removed_constant_features
            ) = remove_constant_columns(df)
            (
                df,
                removed_high_missing_columns
            ) = remove_high_missing_columns(
                df,
                target_column,
                threshold=50
            )
            print(
                "\nDataset loaded successfully"
            )
            break
        except Exception as e:

            print(f"\nERROR:\n{e}")

    print(
    "\nDropped high-missing columns:",
    removed_high_missing_columns
    )

    print(
        f"\nUsing target column: "
        f"{target_column}"
    )


    # -------------------------
    # SPLIT DATA
    # -------------------------
   

    X, y = split_features_target(
        df,
        target_column
    )
    if analysis["problem_type"] == "classification":

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )
        )

    else:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )
        )

    if analysis["problem_type"] == "classification":

        label_encoder = LabelEncoder()

        y_train = label_encoder.fit_transform(
            y_train
        )

        y_test = label_encoder.transform(
            y_test
        )

        joblib.dump(
            label_encoder,
            os.path.join(
                PREPROCESS_FOLDER,
                "label_encoder.joblib"
            )
        )

    else:

        label_encoder_path = os.path.join(
            PREPROCESS_FOLDER,
            "label_encoder.joblib"
        )

        if os.path.exists(
            label_encoder_path
        ):
            os.remove(
                label_encoder_path
            )

    (
        X_train,
        X_test,
        removed_high_cardinality_columns
    ) = remove_high_cardinality_columns(
        X_train,
        X_test
    )

    if analysis["problem_type"] == "regression":

        (
            X_train,
            X_test,
            y_train,
            y_test,
            lower_limit,
            upper_limit,
            train_outliers_removed,
            test_outliers_removed

        ) = handle_outliers(
            X_train,
            X_test,
            y_train,
            y_test
        )

    else:

        lower_limit = None

        upper_limit = None

        train_outliers_removed = 0

        test_outliers_removed = 0

    # target_log_transformed = False

    # if analysis["problem_type"] == "regression":

    #     while True:

    #         choice = input(
    #             "\nApply log transformation to target column? (yes/no): "
    #         ).strip().lower()

    #         if choice in ["yes", "no"]:
    #             break

    #         print(
    #             "\nInvalid input. Please enter yes or no."
    #         )

    #     if choice == "yes":

    #         y_train, y_test = apply_target_log_transformation(
    #             y_train,
    #             y_test
    #         )

    #         target_log_transformed = True

    #         print(
    #             "\nTarget log transformation applied."
    #         )

    # -------------------------
    # SKEWNESS ANALYSIS
    # -------------------------

    skewness_report = detect_skewness(
        X_train
    )

    transform_candidates = []

    if skewness_report:

        transform_candidates = [

            col

            for col, info

            in skewness_report.items()

            if info["recommendation"]
            == "log_transform"
        ]

        if transform_candidates:

            print(
                "\nColumns recommended "
                "for log transformation:\n"
            )

            for col in transform_candidates:

                print(f"- {col}")

        else:

            print(
                "\nNo columns require "
                "log transformation"
            )


    # -------------------------
    # OPTIONAL LOG TRANSFORMATION
    # -------------------------

    transformed_columns = []

    skipped_columns = []

    if len(transform_candidates) > 0:

        while True:

            choice = input(
                "\nApply log transformation "
                "to recommended columns? "
                "(yes/no): "
            ).strip().lower()

            if choice in ["yes", "no"]:

                break

            print(
                "\nInvalid input. "
                "Please enter yes or no."
            )


        if choice == "yes":

            (
                X_train,
                X_test,
                transformed_columns,
                skipped_columns

            ) = apply_log_transformations(

                X_train,
                X_test,
                skewness_report

            )

            if transformed_columns:

                print(
                    "\nLog transformation applied to:"
                )

                for col in transformed_columns:

                    print(f"- {col}")


            if skipped_columns:

                print(
                    "\nSkipped due to negative values:"
                )

                for col in skipped_columns:

                    print(f"- {col}")
    # -------------------------
    # BUILD PIPELINE
    # -------------------------

    preprocessor = build_preprocessor(
        X_train
    )
    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )
    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    # -------------------------
    # SAVE FILES
    # -------------------------

    joblib.dump(
        X_train_processed,
        os.path.join(
            PREPROCESS_FOLDER,
            "X_train.joblib"
        )
    )
    joblib.dump(
        X_test_processed,
        os.path.join(
            PREPROCESS_FOLDER,
            "X_test.joblib"
        )
    )
    joblib.dump(
        y_train,
        os.path.join(
            PREPROCESS_FOLDER,
            "y_train.joblib"
        )
    )
    joblib.dump(
        y_test,
        os.path.join(
            PREPROCESS_FOLDER,
            "y_test.joblib"
        )
    )
    joblib.dump(
        preprocessor,
        os.path.join(
            PREPROCESS_FOLDER,
            "preprocessor.joblib"
        )
    )

    # -------------------------
    # REPORT
    # -------------------------

    preprocessing_report = {

        "target_column":
        target_column,

        "problem_type":
        analysis["problem_type"],

        "removed_constant_columns":
        removed_constant_features,

        "processed_date_columns":
        processed_date_columns,

        "removed_high_cardinality_columns":
        removed_high_cardinality_columns,

        "removed_high_missing_columns":
        removed_high_missing_columns,

        "outlier_method":
        "IQR" if analysis["problem_type"] == "regression"
        else None,

        "outlier_lower_limit":
        lower_limit,

        "outlier_upper_limit":
        upper_limit,

        "train_outliers_removed":
        train_outliers_removed,

        "test_outliers_removed":
        test_outliers_removed,

        "recommended_log_columns":
        transform_candidates,

        "log_transformed_columns":
        transformed_columns,

        # "target_log_transformed":
        # target_log_transformed,

        "skipped_log_columns":
        skipped_columns,

        "train_shape":
        list(X_train.shape),

        "test_shape":
        list(X_test.shape),

        "processed_train_shape":
        list(X_train_processed.shape),

        "processed_test_shape":
        list(X_test_processed.shape),

        "original_feature_count":
        # X.shape[1],
        original_feature_count,

        "processed_feature_count":
        len(feature_names),

        "processed_feature_names":
        feature_names
    }

    save_json(
        preprocessing_report,
        os.path.join(
            "preprocessing",
            "preprocessing_report.json"
        ),
            verbose=False
    )
    print(
        "\nPreprocessing completed "
        "successfully"
    )
    print(
        f"\nFiles saved inside: "
        f"{PREPROCESS_FOLDER}"
    )
    # print(
    #     X_train["ticket"].nunique()
    # )
    # print(
    #     X_train["ticket"].nunique()
    #     /
    #     len(X_train)
    # )


if __name__ == "__main__":
    main()