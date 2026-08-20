#!/usr/bin/env python3
"""
Normalização por idade de um dataset CSV.

Aplica y = x / (a*x + b) para cada ROI usando os parâmetros de
models/normalization/age/age_norm_parameters.csv, e divide Age por 100.

Uso:
    python3 normalize_by_age.py <input_csv> <output_csv> [models_dir]

Exemplo:
    python3 normalize_by_age.py dataset_hani_2026_v2_gender_fix.csv dataset_hani_2026_v2_gender_fix_normalized.csv
"""

import os
import sys

import pandas as pd

COLUMNS_TO_REMOVE = [
    "Run",
    "Subject",
    "Session",
    "CC_Central",
    "CC_Anterior",
    "CC_Posterior",
    "Right-Amygdala",
    "Right-Pallidum",
    "Left_eye_volume",
    "CC_Mid_Anterior",
    "CC_Mid_Posterior",
    "Right_eye_volume",
    "ctx-rh-precentral",
    "ctx-rh-superiorparietal",
    "Right-Cerebellum-Cortex",
    "Right-Cerebellum-White-Matter",
    "Right-Cerebral-White-Matter",
    "ctx-rh-lateralorbitofrontal",
]


def normalize_by_age(input_csv, output_csv, models_dir="./models"):
    df = pd.read_csv(input_csv)
    print(f"Linhas carregadas: {len(df)}")

    to_drop = [c for c in COLUMNS_TO_REMOVE if c in df.columns]
    if to_drop:
        df.drop(columns=to_drop, inplace=True)
        print(f"Colunas removidas: {to_drop}")

    params_path = os.path.join(models_dir, "normalization", "age", "age_norm_parameters.csv")
    params = pd.read_csv(params_path)
    print(f"Parâmetros carregados: {len(params)} ROIs")

    skipped = []
    for _, row in params.iterrows():
        roi = row["ROI"]
        if roi not in df.columns:
            skipped.append(roi)
            continue
        a, b = row["a"], row["b"]
        df[roi] = df[roi] / (a * df[roi] + b)

    if skipped:
        print(f"ROIs sem coluna no dataset (ignorados): {skipped}")

    if "Age" in df.columns:
        df["Age"] = df["Age"] / 100
        print("Age dividida por 100.")

    df.to_csv(output_csv, index=False)
    print(f"CSV normalizado salvo: {output_csv} ({len(df)} linhas, {len(df.columns)} colunas)")


if __name__ == "__main__":
    argv = sys.argv[1:]

    input_csv = argv[0] if len(argv) > 0 else "./dataset_hani_2026_v2_gender_fix.csv"
    output_csv = argv[1] if len(argv) > 1 else "dataset_hani_2026_v2_age_normalized.csv"
    models_dir = argv[2] if len(argv) > 2 else "./models"

    normalize_by_age(input_csv, output_csv, models_dir)
