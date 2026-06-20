import os
import matplotlib.pyplot as plt
import seaborn as sns
from utils import (
    load_dataset,
    load_json
)


OUTPUT_FOLDER = "outputs"
EDA_FOLDER = os.path.join(OUTPUT_FOLDER, "eda")
# DATASET_FOLDER = "datasets"


os.makedirs(EDA_FOLDER, exist_ok=True)


# def load_summary():

#     summary_path = os.path.join(
#         OUTPUT_FOLDER,
#         "dataset_summary.json"
#     )

#     if not os.path.exists(summary_path):
#         raise FileNotFoundError(
#             "dataset_summary.json not found"
#         )

#     with open(summary_path, "r") as f:
#         summary = json.load(f)

#     return summary


# def load_analysis():

#     analysis_path = os.path.join(
#         OUTPUT_FOLDER,
#         "dataset_analysis.json"
#     )

#     if not os.path.exists(analysis_path):
#         raise FileNotFoundError(
#             "dataset_analysis.json not found"
#         )

#     with open(analysis_path, "r") as f:
#         analysis = json.load(f)

#     return analysis


# def load_dataset(file_name):

#     file_path = os.path.join(
#         DATASET_FOLDER,
#         file_name
#     )

#     if not os.path.exists(file_path):
#         raise FileNotFoundError(
#             f"{file_name} not found"
#         )

#     df = pd.read_csv(
#         file_path,
#         sep=None,
#         engine="python"
#     )

#     df.columns = (
#         df.columns
#         .astype(str)
#         .str.strip()
#         .str.replace("'", "", regex=False)
#         .str.replace('"', "", regex=False)
#         .str.lower()
#     )

#     return df


def generate_missing_values_plot(df):

    missing_values = df.isnull().sum()

    missing_values = missing_values[
        missing_values > 0
    ]

    if len(missing_values) == 0:
        print("\nNo missing values found")
        return

    plt.figure(figsize=(8, 5))

    missing_values.sort_values().plot(
        kind="bar"
    )

    plt.title("Missing Values Per Column")
    plt.ylabel("Missing Count")

    output_path = os.path.join(
        EDA_FOLDER,
        "missing_values.png"
    )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print("\nMissing values plot saved")


def generate_target_distribution(
    df,
    target_column,
    problem_type
):

    plt.figure(figsize=(10, 5))

    # classification
    if problem_type == "classification":

        sns.countplot(
            x=df[target_column]
        )

        plt.xticks(rotation=45)

    # regression
    else:

        plt.hist(
            df[target_column].dropna(),
            bins=30
        )

    plt.title(
        f"Target Distribution - {target_column}"
    )

    output_path = os.path.join(
        EDA_FOLDER,
        "target_distribution.png"
    )

    plt.tight_layout()

    plt.savefig(output_path)

    plt.close()

    print("Target distribution plot saved")


def generate_correlation_heatmap(df):

    numerical_df = df.select_dtypes(
        include=["number"]
    )

    if numerical_df.shape[1] < 2:
        print("\nNot enough numerical columns for heatmap")
        return

    if numerical_df.shape[1] > 15:

        print(
            "\nToo many numerical columns."
            " Skipping correlation heatmap."
        )

        return
    
    correlation_matrix = numerical_df.corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm"
    )

    plt.title("Correlation Heatmap")

    output_path = os.path.join(
        EDA_FOLDER,
        "correlation_heatmap.png"
    )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print("Correlation heatmap saved")


def generate_histograms(df):

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns

    if len(numerical_columns) == 0:
        return

    df[numerical_columns].hist(
        figsize=(15, 10),
        bins=20
    )

    plt.tight_layout()

    output_path = os.path.join(
        EDA_FOLDER,
        "numerical_histograms.png"
    )

    plt.savefig(output_path)

    plt.close()

    print("Numerical histograms saved")



def generate_boxplots(df):

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns

    if len(numerical_columns) == 0:
        return

    total_cols = len(numerical_columns)
    if total_cols > 20:
        print("\nToo many numerical columns."
            "Skipping Boxplot.")
        return

    fig, axes = plt.subplots(
        nrows=total_cols,
        figsize=(10, total_cols * 3)
    )

    # single-column edge case
    if total_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, numerical_columns):

        sns.boxplot(
            x=df[col],
            ax=ax
        )

        ax.set_title(f"Boxplot - {col}")

    plt.tight_layout()

    output_path = os.path.join(
        EDA_FOLDER,
        "boxplots.png"
    )

    plt.savefig(output_path)

    plt.close()

    print("Boxplots saved")

# =========================
# CLEAN EDA FOLDER
# =========================

def clean_eda_folder():

    if not os.path.exists(
        EDA_FOLDER
    ):
        return

    for file in os.listdir(
        EDA_FOLDER
    ):

        file_path = os.path.join(
            EDA_FOLDER,
            file
        )

        if file.endswith(".png"):

            try:

                os.remove(
                    file_path
                )

            except Exception:

                pass

def main():

    print("\n=== EDA GENERATION LAYER ===\n")

    # summary = load_summary()
    clean_eda_folder()

    analysis = load_json("dataset_analysis.json")

    print("Analysis loaded successfully")

    while True:

        file_name = input(
            "\nEnter dataset CSV filename: "
        )

        try:

            df = load_dataset(file_name)

            print("\nDataset loaded successfully")

            break

        except FileNotFoundError:
            print("\nFile not found. Please try again.")

        except Exception as e:
            print(f"\nError: {e}")

    target_column = analysis["target_column"]

    problem_type = analysis["problem_type"]

    print(f"\nUsing target column: {target_column}")

    generate_missing_values_plot(df)

    generate_target_distribution(
        df,
        target_column,
        problem_type
    )

    generate_correlation_heatmap(df)

    generate_histograms(df)

    generate_boxplots(df)

    print("\nEDA generation completed")

    print(f"\nPlots saved inside: {EDA_FOLDER}")


if __name__ == "__main__":
    main()