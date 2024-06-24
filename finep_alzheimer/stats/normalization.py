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


def normalization_by_age(data: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """
    Normalize data based on age using pre-calculated parameters.

    This function normalizes the data in a DataFrame based on age using
    pre-calculated parameters stored in a CSV file. The normalization
    parameters are applied to specific regions of interest (ROIs) in the data.

    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame containing the data to be normalized.
    settings : dict
        A dictionary containing settings including the base directory for
        model files.

    Returns
    -------
    pd.DataFrame
        The DataFrame with normalized data.

    Notes
    -----
    - The normalization parameters are read from a CSV file located in the
      directory specified by the `MODELS_BASE_DIR` setting in the `settings`
      dictionary.
    - The ROIs in the data are specified in the "ROI" column of the CSV file.
    - The normalization is applied to each ROI using the formula y = x / (a * x
      + b), where x is the original value, and a and b are the parameters from
      the CSV file.
    - The "Age" column in the data is divided by 100 to normalize age to a
      suitable scale.

    """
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


def normalization_by_min_max_scaler(
    data: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    """
    Normalize data using Min-Max scaling.

    This function normalizes the data in a DataFrame using Min-Max scaling.
    The scaling parameters are loaded from a pre-trained MinMaxScaler model.

    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame containing the data to be normalized.
    settings : dict
        A dictionary containing settings including the base directory for
        model files.

    Returns
    -------
    pd.DataFrame
        The DataFrame with normalized data.

    Notes
    -----
    - The Min-Max scaling parameters and model are loaded from files located
      in the directory specified by the `MODELS_BASE_DIR` setting in the
      `settings` dictionary.
    - The columns of the DataFrame are sorted according to the fit order
      determined during training.
    - The loaded MinMaxScaler model is used to transform the sorted data.
    - The normalized data is returned as a DataFrame.
    """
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
) -> pd.DataFrame:
    """
    Normalize data in a DataFrame according to a sequence of normalization
    processes.

    This function normalizes the data in a DataFrame according to a sequence
    of normalization processes specified by `seq`. Each normalization process
    is applied in sequence, and the result is returned as a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing the data to be normalized.
    seq : str or list
        A string or list of strings specifying the sequence of normalization
        processes to be applied. Valid values are "age" and "minmax"
        representing normalization by age and Min-Max scaling, respectively.
    settings : dict
        A dictionary containing settings including the base directory for
        model files.
    to_remove : str, list, or None, optional
        A string or list of strings specifying the columns to be removed
        before normalization. Default is None.

    Returns
    -------
    pd.DataFrame
        The DataFrame with normalized data.

    Notes
    -----
    - If `seq` is a string, it will be converted to a list containing that
      string.
    - If `to_remove` is provided, the specified columns will be removed from
      the DataFrame before normalization.
    - Available normalization processes are "age" for normalization by age and
      "minmax" for Min-Max scaling.
    - The normalization processes are applied sequentially to the DataFrame
      in the order specified by `seq`.
    """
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
