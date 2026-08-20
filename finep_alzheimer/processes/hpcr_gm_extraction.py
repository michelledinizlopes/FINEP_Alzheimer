import asyncio
import logging
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.hpcr_gm_extraction import hpcr_gm_extractor
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func


def call_hpcr_gm_extraction(
    engine: object,
    ENABLED: bool,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)
    logger = logging.getLogger(__name__)

    if ENABLED is False:
        if CAST:
            stored = cast_func(
                stored=stored,
                name=call_hpcr_gm_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
        return stored

    rois_dir = pipeline_settings["OUTPUT_ROIS_DIR"]
    if not os.path.isdir(rois_dir):
        raise FileNotFoundError(
            f"OUTPUT_ROIS_DIR does not exist: {rois_dir}"
        )

    keywords = ("entorhinal", "Hippocampus", "parahippocampal")
    rois = {"left": [], "right": [], "both": []}
    for root, _, files in os.walk(rois_dir):
        for name in files:
            if not name.endswith(".nii.gz"):
                continue
            if not any(k in name for k in keywords):
                continue
            _, _roi = read_nifti_file(src=os.path.join(root, name))
            if "_left" in name:
                rois["left"].append(_roi)
            elif "_right" in name:
                rois["right"].append(_roi)
            else:
                rois["both"].append(_roi)

    logger.info(
        "hpcr_gm rois loaded: left=%d right=%d both=%d",
        len(rois["left"]),
        len(rois["right"]),
        len(rois["both"]),
    )

    if not any(rois.values()):
        raise FileNotFoundError(
            f"No ROI NIfTI files matched in {rois_dir}"
        )

    stored = hpcr_gm_extractor(rois=rois)

    if CAST:
        stored = cast_func(
            stored=stored,
            name=call_hpcr_gm_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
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

