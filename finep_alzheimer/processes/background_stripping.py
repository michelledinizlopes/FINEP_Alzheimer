import asyncio
from copy import deepcopy
from typing import Union

from finep_alzheimer.preproc import background_stripping
from finep_alzheimer.utils.nifti import save_async
from finep_alzheimer.utils.posproc import cast_func


def call_background_stripping(
    engine: object,
    ENABLED: bool,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_background_stripping.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored
    stored = background_stripping(src=stored[0])
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_background_stripping.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for data, suffix in zip(stored, ["NoBackground", "HeadMask"]):
            asyncio.run(
                save_async(
                    src=data,
                    filename=pipeline_settings["FILENAME"],
                    header=None,
                    affine=engine.raw_affine,
                    suffix=suffix,
                    filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
                )
            )
    return stored
