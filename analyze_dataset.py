from utils import (
    load_dataset,
    load_json,
    save_json,
    # show_available_datasets
)
from pandas.api.types import ( is_string_dtype, is_bool_dtype, is_numeric_dtype )


# OUTPUT_FOLDER = "outputs"
# DATASET_FOLDER = "datasets"


# def load_summary():
#     summary_path = os.path.join(
#         OUTPUT_FOLDER,
#         "dataset_summary.json"
#     )
#     if not os.path.exists(summary_path):
#         raise FileNotFoundError(
#             "dataset_summary.json not found. Run upload_dataset.py first."
#         )
#     with open(summary_path, "r") as f:
#         summary = json.load(f)
#     return summary


# def load_raw_dataset(file_name):
#     file_path = os.path.join(
#         DATASET_FOLDER,
#         file_name
#     )
#     if not os.path.exists(file_path):
#         raise FileNotFoundError(f"{file_name} not found")
#     # df = pd.read_csv(file_path, sep=None, engine="python")
#     # df = pd.read_csv(file_path, sep=None, engine="python")
#     df = pd.read_csv(file_path, sep=None, engine="python")

#     df.columns = (
#         df.columns
#         .astype(str)
#         .str.strip()
#         .str.replace("'", "", regex=False)
#         .str.replace('"', "", regex=False)
#         .str.strip()
#         .str.lower()
#     )


#     return df


# def detect_problem_type(df, target_column):

#     dtype = str(df[target_column].dtype)
#     unique_values = df[target_column].nunique()
#     total_rows = len(df)

#     unique_ratio = unique_values / total_rows

#     # categorical/string/bool targets
#     if dtype in ["object", "bool","string","str"]:
#         return "classification"

#     # numeric targets
#     if "int" in dtype or "float" in dtype:

#         if unique_ratio < 0.05:
#             return "classification"

#         return "regression"

#     return "unknown"



def detect_problem_type(df, target_column):

    unique_values = df[target_column].nunique()

    # classification targets
    if (
        is_string_dtype(df[target_column])
        or is_bool_dtype(df[target_column])
    ):
        return "classification"

    # numeric targets
    if is_numeric_dtype(df[target_column]):

        if unique_values <= 20:
            return "classification"

        return "regression"

    return "unknown"


def detect_constant_columns(df):

    constant_columns = []

    for col in df.columns:

        if df[col].nunique(dropna=False) <= 1:
            constant_columns.append(col)

    return constant_columns


def detect_high_cardinality(df):

    high_cardinality_columns = []

    for col in df.select_dtypes(include=["object","string"]).columns:

        unique_ratio = df[col].nunique() / len(df)

        if unique_ratio > 0.5:
            high_cardinality_columns.append(col)

    return high_cardinality_columns


def analyze_class_imbalance(df, target_column, problem_type):

    if problem_type != "classification":
        return {}

    class_distribution = (
        df[target_column]
        .value_counts()
        .to_dict()
    )

    return class_distribution



def calculate_dataset_health_score(df):

    score = 100

    # Missing values penalty
    missing_percentage = (
        df.isnull().sum().sum()
        / (df.shape[0] * df.shape[1])
    ) * 100

    score -= missing_percentage

    # Duplicate rows penalty
    duplicate_percentage = (
        df.duplicated().sum() / len(df)
    ) * 100

    score -= duplicate_percentage

    # Prevent negative score
    score = max(0, round(score, 2))

    return score


# def suggest_target_column(df):

#     possible_targets = [
#         "target",
#         "label",
#         "class",
#         "price",
#         "salary",
#         "outcome",
#         "survived"
#     ]

#     for col in df.columns:

#         if col.lower() in possible_targets:
#             return col

#     # fallback
#     return df.columns[-1]



def suggest_target_column(df):

    possible_targets = [
        "target",
        "label",
        "class",
        "price",
        "salary",
        "diagnosis",
        "outcome",
        "survived",
        "quality",
        "charges"
    ]

    ignore_columns = [
        "id",
        "index",
        "customer_id",
        "user_id"
    ]

    # direct target-name match
    # for col in df.columns:

    #     col_lower = col.lower()

    #     if col_lower in possible_targets:
    #         return col

    # # avoid obvious ID columns
    # filtered_columns = [
    #     col for col in df.columns
    #     if col.lower() not in ignore_columns
    # ]

    # # fallback
    # return filtered_columns[-1]
    best_column = None
    best_score = -999999

    for col in df.columns:

        col_lower = col.lower()

        if col_lower in ignore_columns:
            continue

        score = 0

        unique_values = df[col].nunique()

        # -------------------------
        # -------------------------

        if col_lower in possible_targets:
            score += 1000

        # -------------------------
        # Object/String columns
        # -------------------------

        if is_string_dtype(df[col]):
            score += 30

        # -------------------------
        # Boolean columns
        # -------------------------

        if is_bool_dtype(df[col]):
            score += 25

        # -------------------------
        # Binary columns
        # -------------------------

        if unique_values == 2:
            score += 25

        # -------------------------
        # Low-cardinality columns
        # -------------------------

        elif unique_values <= 20:
            score += 15

        # -------------------------
        # Penalize high-cardinality
        # object columns
        # -------------------------

        if (
            is_string_dtype(df[col])
            and unique_values > 50
        ):
            score -= 20

        # -------------------------
        # Keep best column
        # -------------------------

        if score >= best_score:

            best_score = score

            best_column = col

    return best_column



# def detect_feature_types(df):

#     feature_types = {

#         "numerical_continuous": [],
#         "numerical_discrete": [],

#         "categorical": [],

#         "binary": [],

#         "identifier": []
#     }

#     total_rows = len(df)

#     for col in df.columns:

#         series = df[col]

#         unique_values = series.nunique()

#         unique_ratio = unique_values / total_rows

#         dtype = str(series.dtype).lower()

#         col_lower = col.lower()

#         # -------------------------
#         # IDENTIFIER DETECTION
#         # -------------------------

#         if (
#             "id" in col_lower
#             or unique_ratio > 0.95
#         ):

#             feature_types["identifier"].append(col)

#             continue

#         # -------------------------
#         # BINARY DETECTION
#         # -------------------------

#         if unique_values <= 2:

#             feature_types["binary"].append(col)

#             continue

#         # -------------------------
#         # CATEGORICAL DETECTION
#         # -------------------------

#         if (
#             "object" in dtype
#             or "string" in dtype
#             or "str" in dtype
#             or "bool" in dtype
#         ):

#             feature_types["categorical"].append(col)

#             continue

#         # -------------------------
#         # NUMERICAL DETECTION
#         # -------------------------

#         if (
#             "int" in dtype
#             or "float" in dtype
#         ):

#             # low-cardinality numeric
#             if unique_values <= 20:

#                 feature_types[
#                     "numerical_discrete"
#                 ].append(col)

#             else:

#                 feature_types[
#                     "numerical_continuous"
#                 ].append(col)

#     return feature_types




def analyze(summary, df, target_column):

    rows = summary["rows"]
    columns = summary["columns"]

    duplicate_rows = int(df.duplicated().sum())

    missing_values = summary["missing_values"]

    # New computation (analysis stage responsibility)
    missing_percentage = (
        df.isnull().sum() / len(df)
    ) * 100

    missing_percentage = (
        missing_percentage[missing_percentage > 0]
        .round(2)
        .to_dict()
    )

    # New intelligence: unique values per column
    unique_values = {
        col: int(df[col].nunique())
        for col in df.columns
    }

    # Statistical summary
    numerical_summary = df.describe(include=["number"]).round(2).to_dict()

    problem_type = detect_problem_type(
        df,
        target_column
    )
    constant_columns = detect_constant_columns(df)

    high_cardinality_columns = detect_high_cardinality(df)

    class_distribution = analyze_class_imbalance(
        df,
        target_column,
        problem_type
    )

    dataset_health_score = calculate_dataset_health_score(df)

    # feature_types = detect_feature_types(df)

    analysis = {
        "rows": rows,
        "columns": columns,

        "target_column": target_column,
        "problem_type": problem_type,

        "duplicate_rows": duplicate_rows,

        "missing_values": missing_values,
        "missing_percentage": missing_percentage,

        # "feature_types": feature_types,
        "unique_values": unique_values,
        "constant_columns": constant_columns,

        "high_cardinality_columns": high_cardinality_columns,

        "class_distribution": class_distribution,

        "dataset_health_score": dataset_health_score,
        "numerical_summary": numerical_summary
    }

    return analysis

# def save_analysis(analysis):
#     output_path = os.path.join(
#         OUTPUT_FOLDER,
#         "dataset_analysis.json"
#     )
#     with open(output_path, "w") as f:
#         json.dump(analysis, f, indent=4)
#     print("\nDataset analysis saved successfully")
#     print(f"Saved at: {output_path}")


def main():

    print("\n=== DATASET ANALYSIS LAYER ===\n")
    summary = load_json(
    "dataset_summary.json"
)
    print("\nLoaded dataset summary successfully")

    print("\nColumns detected:")
    print(summary["column_names"])


    

    while True:

        file_name = input("\nEnter dataset CSV filename: ")

        try:
            df = load_dataset(file_name)
            print("\nDataset loaded successfully")



            suggested_target = suggest_target_column(df)

            print(f"\nSuggested target column: {suggested_target}")
            break

        except FileNotFoundError:
            print("\nFile not found. Please check filename and try again.")

        except ValueError as ve:
            print(f"\nInvalid file: {ve}")
        # df = load_raw_dataset(file_name)
    # ADD THIS HERE (temporary debug)
    # print("\nDEBUG COLUMN NAMES:")
    # print([repr(c) for c in df.columns])

    # print("\nAvailable columns:")
    # print(df.columns.tolist())
    # print("\n")
    # print(df.head())

    # target_column = input(
    #     "\nEnter target column: "
    # )
    # target_column = target_column.strip().lower()

    # if target_column not in df.columns:
    #     print("\nAvailable columns:", df.columns.tolist())
    #     raise ValueError(f"Target column '{target_column}' not found")



    while True:

        target_column = input(
            "\nEnter target column: "
        )

        target_column = (
            target_column
            .strip()
            .replace("'", "")
            .replace('"', "")
            .lower()
        )

        if target_column in df.columns:
            break

        print(f"\n'{target_column}' column not found.")
        print("Please enter a valid target column.")





    analysis = analyze(summary, df, target_column)

    print("\n===== ANALYSIS RESULT =====\n")
    # print(df.head())
    # print((df["price"] == 0).sum())
    # print(df["price"].sort_values(
    # ascending=False
    # ).head(20))

    print(f"Target: {analysis['target_column']}")
    print(f"Problem Type: {analysis['problem_type']}")
    print(f"Duplicate Rows: {analysis['duplicate_rows']}")

    save_json(
    analysis,
    "dataset_analysis.json"
)


if __name__ == "__main__":
    main()