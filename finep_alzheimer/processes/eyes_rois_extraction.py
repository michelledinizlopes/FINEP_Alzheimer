import asyncio
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.eyes import eyes_extractor
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func


def call_eyes_rois_extraction(
    engine: object,
    ENABLED: bool,
    THRESHOLD: float,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_eyes_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    img_name = "orig_nu.mgz"
    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    img_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], img_name)
    atlas_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], atlas_name)
    hdr, img, affine = read_nifti_file(
        src=img_path,
        return_affine=True,
    )
    hdr, atlas, affine = read_nifti_file(
        src=atlas_path,
        return_affine=True,
    )

    stored = eyes_extractor(
        src=img,
        threshold=THRESHOLD,
        model_base_path=pipeline_settings["MODELS_BASE_DIR"],
    )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_eyes_rois_extraction.__name__,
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
                    filepath=pipeline_settings["OUTPUT_ROIS_DIR"],
                )
            )

    return stored
