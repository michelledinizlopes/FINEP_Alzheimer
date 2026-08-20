import asyncio
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.hpcr_mask_extraction import FillMethod
from finep_alzheimer.posproc.hpcr_wm_extraction import hpcr_wm_extractor
from finep_alzheimer.utils.nifti import save_async
from finep_alzheimer.utils.posproc import cast_func, read_stored_or_files


def call_hpcr_wm_extraction(
    engine: object,
    ENABLED: bool,
    METHOD: Union[str, None],
    ITERATIONS: int,
    KERNELRADIUS: int,
    SAVE: bool,
    SAVE_HISTOGRAM: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_hpcr_wm_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    data = read_stored_or_files(
        stored=stored,
        target_files="image",
        target_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
    )

    method = FillMethod(METHOD.lower()) if METHOD else FillMethod.CLOSING
    stored = hpcr_wm_extractor(
        src=data,
        save_hist=SAVE_HISTOGRAM,
        output_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
        method=method,
        kernel_radius=int(KERNELRADIUS),
        iterations=int(ITERATIONS),
    )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_hpcr_wm_extraction.__name__,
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
