import os

import joblib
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


def normalization_by_age(data: pd.DataFrame, settings: dict):
    data.drop(COLUMNS_TO_REMOVE, axis=1, inplace=True)
    params = pd.read_csv(
        os.path.join(
            settings["MODELS_BASE_DIR"],
            "normalization",
            "age",
            "age_norm_parameters.csv",
        )
    )

    for _, row in params.iterrows():
        roi = row["ROI"]
        x = data.loc[0, roi]
        y = x / (row["a"] * x + row["b"])
        data.loc[0, roi] = y

    data.loc[0, "Age"] = data.loc[0, "Age"] / 100

    return data


def normalization_by_min_max_scaler(data: pd.DataFrame, settings: dict):
    data.drop(COLUMNS_TO_REMOVE, axis=1, inplace=True)
    BASE_MODEL_PATH = os.path.join(
        settings["MODELS_BASE_DIR"],
        "normalization",
        "MinMaxScaler",
    )
    model = joblib.load(
        os.path.join(BASE_MODEL_PATH, "MinMaxScaler_model.pkl")
    )

    fit_order = joblib.load(os.path.join(BASE_MODEL_PATH, "fit_order.pkl"))

    sort_data = data[fit_order]
    scaled = model.transform(sort_data)
    scaled_df = pd.DataFrame(scaled, columns=sort_data.columns)

    return scaled_df


def data_normalizer(
    df: pd.DataFrame,
    seq: str | list,
    settings: dict,
    to_remove: str | list | None,
):
    if isinstance(seq, str):
        seq = [seq]

    if to_remove:
        df.drop(to_remove, axis=1, inplace=True)

    processes = {
        "age": normalization_by_age,
        "minmax": normalization_by_min_max_scaler,
    }

    response = df
    for process in seq:
        response = processes[process.lower()](response, settings=settings)

    return response
