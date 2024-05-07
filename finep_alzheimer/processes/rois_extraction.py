import asyncio
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.rois import multi_rois_extractor
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func


def call_rois_extraction(
    engine: object,
    ENABLED: bool,
    ROIS: Union[str, list],
    HEMISPHERE: Union[str, list],
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    hdr, atlas, affine = read_nifti_file(
        src=os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], atlas_name),
        return_affine=True,
    )

    engine.affine, engine.header = affine, hdr

    stored = multi_rois_extractor(
        atlas=atlas, structure=ROIS, hemisphere=HEMISPHERE
    )
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_rois_extraction.__name__,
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
