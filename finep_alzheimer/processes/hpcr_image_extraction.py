import asyncio
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.hpcr_image_extraction import hpcr_image_extractor
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func, read_stored_or_files


def call_hpcr_image_extraction(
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
                name=call_hpcr_image_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    data = read_stored_or_files(
        stored=stored,
        target_files="mask",
        target_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
    )
    _, orig = read_nifti_file(
        src=os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], "orig_nu.mgz")
    )
    stored = hpcr_image_extractor(src=orig, masks=data)

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_hpcr_image_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_HPCR_DIR"],
                )
            )
    return stored
