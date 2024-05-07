import asyncio
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.choroid_fissure import choroid_fissure_extractor
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func


def call_choroidal_rois_extraction(
    engine: object,
    ENABLED: bool,
    HEMISPHERE: Union[str, list],
    THRESHOLD: Union[str, float, tuple, list],
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_choroidal_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    atlas_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], atlas_name)
    hdr, atlas, affine = read_nifti_file(
        src=atlas_path,
        return_affine=True,
    )

    threshold = THRESHOLD
    hemisphere = HEMISPHERE

    if isinstance(threshold, str):
        threshold = [float(threshold)]

    if isinstance(hemisphere, str):
        hemisphere = [hemisphere]
        if len(threshold) > 1:
            raise ValueError(
                "Only one hemisphere was inputed with two or more thresholds"
            )

    stored = choroid_fissure_extractor(
        src=stored,
        atlas=atlas,
        threshold=threshold,
        hemisphere=hemisphere,
        model_base_path=pipeline_settings["MODELS_BASE_DIR"],
    )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_choroidal_rois_extraction.__name__,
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
