import json
import os
from copy import deepcopy

import nibabel as nib
import pandas as pd

from finep_alzheimer.posproc.choroid_metrics import choroid_metrics
from finep_alzheimer.stats.normalization import data_normalizer


def call_choroid_metrics(
    engine: object,
    ENABLED: bool,
    HEMISPHERE: str | list,
    THRESHOLD: str,
    SAVE: bool,
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        return stored

    if not isinstance(stored, dict):
        filepath = os.path.join(
            pipeline_settings["OUTPUT_DSESSION_DIR"], "prediction.json"
        )
        with open(filepath, "r") as file:
            stored = json.load(file)

    if isinstance(HEMISPHERE, str):
        HEMISPHERE = [HEMISPHERE]

    for hemi in HEMISPHERE:
        maskpath = os.path.join(
            pipeline_settings["OUTPUT_ROIS_DIR"],
            f"choroid-fissure_{hemi.lower()}.nii.gz",
        )
        mask = nib.load(maskpath).get_fdata()
        stored[0][f"choroid_metrics_{hemi.lower()}"] = choroid_metrics(
            src=mask, threshold=int(THRESHOLD)
        )

    if SAVE:
        output_path = os.path.join(
            pipeline_settings["OUTPUT_DSESSION_DIR"], "prediction.json"
        )
        with open(output_path, "w") as file:
            json.dump(stored, file, indent=2)

    return stored
