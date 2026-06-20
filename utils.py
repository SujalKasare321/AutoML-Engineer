import os
import json
import pandas as pd


DATASET_FOLDER = "datasets"
OUTPUT_FOLDER = "outputs"


# =========================
# COLUMN CLEANING
# =========================

def clean_column_names(df):

    df.columns = (

        df.columns
        .astype(str)
        .str.strip()
        .str.replace("'", "", regex=False)
        .str.replace('"', "", regex=False)
        .str.lower()
    )

    return df

def convert_numeric_strings(df):

    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        non_null_ratio = (
            converted.notna().sum()
            / len(df)
        )

        if non_null_ratio >= 0.90:

            df[col] = converted

    return df

# =========================
# DATASET LOADING
# =========================

def load_dataset(file_name):

    file_path = os.path.join(
        DATASET_FOLDER,
        file_name
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_name} not found"
        )

    if not file_name.endswith(".csv"):

        raise ValueError(
            "Only CSV files are supported"
        )

    df = pd.read_csv(
        file_path,
        sep=None,
        engine="python"
    )

    df = clean_column_names(df)
    df = convert_numeric_strings(df)

    return df


# =========================
# JSON LOADING
# =========================

def load_json(file_name):

    file_path = os.path.join(
        OUTPUT_FOLDER,
        file_name
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_name} not found"
        )

    with open(file_path, "r") as f:

        data = json.load(f)

    return data


# =========================
# JSON SAVING
# =========================

def save_json(data, file_name,verbose=True):

    output_path = os.path.join(
        OUTPUT_FOLDER,
        file_name
    )
    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    with open(output_path, "w") as f:

        json.dump(data, f, indent=4)

    if verbose:

        print(
            f"\n{file_name} saved successfully"
        )

        print(
            f"Saved at: {output_path}"
        )

    # print(f"\n{file_name} saved successfully")

    # print(f"Saved at: {output_path}")


# =========================
# DATASET DISPLAY
# =========================

def show_available_datasets():

    dataset_files = [

        file

        for file in os.listdir(DATASET_FOLDER)

        if file.endswith(".csv")
    ]

    if len(dataset_files) == 0:

        print("\nNo CSV datasets found")

        return

    print("\nAvailable datasets:\n")

    for file in dataset_files:

        print(f"- {file}")