from copy import deepcopy


def call_stats_normalization(
    engine: object, ENABLED: bool, NORMALIZATION: bool, FILENAME
):
    if ENABLED is False:
        return

    pipeline_settings = deepcopy(engine.pipeline_settings)

    return pipeline_settings
