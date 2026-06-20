import pandas as pd

from utils import (
    load_dataset,
    save_json,
    show_available_datasets
)


# DATASET_FOLDER = "datasets"
# OUTPUT_FOLDER = "outputs"

# os.makedirs(DATASET_FOLDER, exist_ok=True) 
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# def load_dataset(file_name):
#     file_path = os.path.join(DATASET_FOLDER, file_name)
#     if not os.path.exists(file_path):
#         raise FileNotFoundError(f"{file_name} not found inside datasets")
#     if not file_name.endswith(".csv"):
#         raise ValueError("Only CSV files are supported")
#     df = pd.read_csv(file_path, sep=None, engine="python")

    # return df


def generate_dataset_summary(df):

    # Detect datetime columns
    for col in df.columns:

        if (
            str(df[col].dtype) in ["object", "string", "str"]
            and any(
                keyword in col.lower()
                for keyword in ["date", "time", "year", "dt", "timestamp", "dob", "created"]
            )
        ):

            try:

                converted_col = pd.to_datetime(
                    df[col],
                    errors="coerce"
                )
                valid_dates = converted_col.notnull().sum()
                
                if valid_dates > len(df) * 0.7:
                    df[col] = converted_col

            except Exception:
                pass

    # Numerical columns
    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    # Boolean columns
    boolean_columns = df.select_dtypes(
        include=["bool"]
    ).columns.tolist()

    # Datetime columns
    datetime_columns = df.select_dtypes(
        include=["datetime64[ns]"]
    ).columns.tolist()

    # Missing values
    missing_values = (
        df.isnull()
        .sum()[df.isnull().sum() > 0]
        .to_dict()
    )

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "boolean_columns": boolean_columns,
        "datetime_columns": datetime_columns,
        "missing_values": missing_values
    }

    return summary

    # save_summary(summary):

#     output_path = os.path.join(
#         OUTPUT_FOLDER,
#         "dataset_summary.json"
#     )

#     with open(output_path, "w") as f:
#         json.dump(summary, f, indent=4)

#     print("\nDataset summary saved successfully")
#     print(f"Saved at: {output_path}")
# def convert_numeric_strings(df):

#     for col in df.select_dtypes(
#         include=["object", "string"]
#     ).columns:

#         converted = pd.to_numeric(
#             df[col],
#             errors="coerce"
#         )

#         non_null_ratio = (
#             converted.notna().sum()
#             / len(df)
#         )

#         if non_null_ratio >= 0.90:

#             df[col] = converted

#     return df

def main():

    print("\n=== DATASET UPLOAD SYSTEM ===\n")
    show_available_datasets()

    # file_name = input("Enter dataset CSV filename: ")

    while True:

        file_name = input(
            "\nEnter dataset CSV filename: "
        )

        try:

            df = load_dataset(file_name)

            print("\nDataset loaded successfully\n")

            break

        except Exception as e:

            print(f"\nERROR:\n{e}")
    



    summary = generate_dataset_summary(df)

    print("===== DATASET SUMMARY =====\n")

    print(f"Rows: {summary['rows']}")

    print(f"Columns: {summary['columns']}")

    print("\nNumerical Columns:")

    print(summary["numerical_columns"])

    print("\nCategorical Columns:")

    print(summary["categorical_columns"])

    print("\nBoolean Columns:")

    print(summary["boolean_columns"])

    print("\nDatetime Columns:")

    print(summary["datetime_columns"])

    print("\nMissing Values:")

    print(summary["missing_values"])

    save_json(
        summary,
        "dataset_summary.json"
    )
    # print(df.dtypes)

if __name__ == "__main__":
    main()