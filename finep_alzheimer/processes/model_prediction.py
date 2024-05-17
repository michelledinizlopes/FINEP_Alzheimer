import json
import os
from copy import deepcopy

import joblib
import pandas as pd


def call_model_prediction(
    engine: object,
    ENABLED: bool,
    THRESHOLD: str,
    SAVE: bool,
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        return stored

    if not isinstance(stored, pd.DataFrame):
        stored = pd.read_csv(
            os.path.join(
                pipeline_settings["OUTPUT_DSESSION_DIR"],
                "full_stats_normalized.csv",
            )
        )

    # Load model
    BASE_MODEL_PATH = os.path.join(
        pipeline_settings["MODELS_BASE_DIR"],
        "ad_predictor",
    )
    FIT_ORDER_PATH = os.path.join(
        pipeline_settings["MODELS_BASE_DIR"],
        "normalization",
        "MinMaxScaler",
        "fit_order.pkl",
    )

    model = joblib.load(os.path.join(BASE_MODEL_PATH, "predict_model.joblib"))

    fit_order = list(joblib.load(FIT_ORDER_PATH))
    if "GENDER" in fit_order:
        fit_order.remove("GENDER")
    stored = stored[fit_order]

    response = model.predict_proba(stored).tolist()[0]

    # Load real data extracted with the pipeline
    FILENAME_FULL_DATA = "full_stats.csv"
    stored = pd.read_csv(
        os.path.join(
            pipeline_settings["OUTPUT_DSESSION_DIR"], FILENAME_FULL_DATA
        ),
    )

    if response[1] >= float(THRESHOLD):
        stored["AD"] = 1
    else:
        stored["AD"] = 0

    stored = stored.to_dict("records")

    if SAVE:
        PREDICTION_FILEPATH = os.path.join(
            pipeline_settings["OUTPUT_DSESSION_DIR"], "prediction.json"
        )
        with open(PREDICTION_FILEPATH, "w") as file:
            json.dump(stored, file, indent=2)

    return stored
