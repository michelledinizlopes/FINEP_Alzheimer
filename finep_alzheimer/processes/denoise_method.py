from copy import deepcopy
from typing import Union

from finep_alzheimer.preproc import denoise_method
from finep_alzheimer.utils.nifti import save
from finep_alzheimer.utils.posproc import cast_func


def call_denoise_method(
    engine: object,
    ENABLED: bool,
    METHOD: str,
    PARAMS: dict,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_denoise_method.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored
    stored = denoise_method(src=stored, METHOD=METHOD, **PARAMS)
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_denoise_method.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        save(
            src=stored,
            filename=pipeline_settings["FILENAME"],
            header=None,
            affine=engine.raw_affine,
            suffix="denoise",
            filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
        )
    return stored
