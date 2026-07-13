# ===============================================
# Kubernetes Traces — Clean EDA Automation Script
# ===============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from pathlib import Path

# -----------------------------
# CONFIGURATION
# -----------------------------
DATA_PATH = "data"           # folder containing CSV files
EDA_PATH = "EDA"             # output folder
os.makedirs(EDA_PATH, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def save_summary(df, save_dir, filename):
    summary_path = os.path.join(save_dir, f"{filename}_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"===== {filename} =====\n")
        f.write(f"Shape: {df.shape}\n\n")
        f.write("=== Column Info ===\n")
        f.write(str(df.dtypes) + "\n\n")
        f.write("=== Missing Values ===\n")
        f.write(str(df.isnull().sum()) + "\n\n")
        f.write("=== Descriptive Statistics ===\n")
        f.write(str(df.describe(include='all')) + "\n")
    print(f"Summary saved to: {summary_path}")


def plot_correlation(df, save_dir):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] > 1:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "correlation_heatmap.png"))
        plt.close()


def plot_distributions(df, save_dir):
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns
                    if col not in ['sn', 'name']]
    if not numeric_cols:
        return

    n = len(numeric_cols)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col], kde=True, bins=30, ax=axes[i])
        axes[i].set_title(f"Distribution of {col}")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "numeric_distributions.png"))
    plt.close()


def plot_categorical(df, save_dir):
    cat_cols = [col for col in df.select_dtypes(include=["object", "category"]).columns
                if col not in ['sn', 'name']]
    if not cat_cols:
        return

    n = len(cat_cols)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        top_values = df[col].value_counts().nlargest(10)  # show top 10 for clarity
        sns.barplot(y=top_values.index, x=top_values.values, ax=axes[i])
        axes[i].set_title(f"Category Distribution of {col}")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "categorical_distributions.png"))
    plt.close()


def perform_eda(file_path):
    filename = Path(file_path).stem
    print(f"\nProcessing: {filename}")

    # Create subfolder
    file_save_dir = os.path.join(EDA_PATH, filename)
    os.makedirs(file_save_dir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(file_path)

    # Run all analyses
    save_summary(df, file_save_dir, filename)
    plot_correlation(df, file_save_dir)
    plot_distributions(df, file_save_dir)
    plot_categorical(df, file_save_dir)

    print(f"EDA completed for {filename}. Output folder: {file_save_dir}")


# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    csv_files = glob.glob(os.path.join(DATA_PATH, "*.csv"))
    if not csv_files:
        print("No CSV files found in the data folder.")
    else:
        print(f"Found {len(csv_files)} CSV files. Starting EDA...\n")
        for f in csv_files:
            try:
                perform_eda(f)
            except Exception as e:
                print(f"[ERROR] {f}: {e}")
        print("\nAll EDA reports saved in the 'EDA/' directory.")