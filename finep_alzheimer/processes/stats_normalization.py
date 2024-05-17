import os
from copy import deepcopy

import pandas as pd

from finep_alzheimer.stats.normalization import data_normalizer


def call_stats_normalization(
    engine: object,
    ENABLED: bool,
    NORMALIZATION: bool,
    COLUMNSTOREMOVE: str | list,
    SAVE: bool,
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        return stored

    if not isinstance(stored, pd.DataFrame):
        stored = pd.read_csv(
            os.path.join(
                pipeline_settings["OUTPUT_DSESSION_DIR"], "full_stats.csv"
            )
        )
    stored = data_normalizer(
        df=stored,
        seq=NORMALIZATION,
        settings=pipeline_settings,
        to_remove=COLUMNSTOREMOVE,
    )

    if SAVE:
        FILENAME = "full_stats_normalized.csv"
        stored.to_csv(
            os.path.join(pipeline_settings["OUTPUT_DSESSION_DIR"], FILENAME),
            index=False,
        )

    return stored
