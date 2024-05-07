import asyncio
from copy import deepcopy
from typing import Union

from finep_alzheimer.preproc import bias_field_correction
from finep_alzheimer.utils.nifti import save_async
from finep_alzheimer.utils.posproc import cast_func


def call_n4_bias_field_correction(
    engine: object,
    ENABLED: bool,
    ITERATIONS: int,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            stored = cast_func(
                stored=stored,
                name=call_n4_bias_field_correction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
        return stored
    head_mask = stored[1]
    stored = stored[0]
    for _ in range(int(ITERATIONS)):
        stored = bias_field_correction(
            src=stored, head_mask=head_mask, shrinkFactor=4
        )

    if CAST:
        stored = cast_func(
            stored=stored,
            name=call_n4_bias_field_correction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
    if SAVE:
        asyncio.run(
            save_async(
                src=stored[0],
                filename=pipeline_settings["FILENAME"],
                header=None,
                affine=engine.raw_affine,
                suffix="N4BiasFieldCorrection",
                filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
            )
        )
    return stored
