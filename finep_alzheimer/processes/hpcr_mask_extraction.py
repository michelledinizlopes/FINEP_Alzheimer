import asyncio
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.hpcr_mask_extraction import (
    FillMethod,
    hpcr_mask_extractor,
)
from finep_alzheimer.utils.nifti import read_nifti_file, save_async
from finep_alzheimer.utils.posproc import cast_func


def call_hpcr_mask_extraction(
    engine: object,
    ENABLED: bool,
    METHOD: Union[str, None],
    ITERATIONS: int,
    KERNELRADIUS: int,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_hpcr_mask_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    # Gets rois from stored param, this data needs to be a RoiStructure object
    try:
        data = {"left": [], "right": [], "both": []}
        for _roi in stored:
            if any(
                n in _roi.structure
                for n in ["entorhinal", "Hippocampus", "parahippocampal"]
            ):
                if _roi.hemisphere == "left":
                    data["left"].append(_roi.data)
                elif _roi.hemisphere == "right":
                    data["right"].append(_roi.data)
                else:
                    data["both"].append(_roi.data)

    # Gets rois from saved files into rois directory
    except Exception:
        data = {"left": [], "right": [], "both": []}
        try:
            for root, _, files in os.walk(
                pipeline_settings["OUTPUT_ROIS_DIR"]
            ):
                for name in files:
                    if any(
                        n in name
                        for n in [
                            "entorhinal",
                            "Hippocampus",
                            "parahippocampal",
                        ]
                    ):
                        if "left" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["left"].append(_roi)
                        elif "right" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["right"].append(_roi)
                        else:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["both"].append(_roi)
        except Exception:
            raise FileNotFoundError(
                "No Rois files found at "
                f"{pipeline_settings['OUTPUT_ROIS_DIR']}"
            )
    finally:
        method = (
            FillMethod(METHOD.lower()) if METHOD else FillMethod.CLOSING
        )
        stored = hpcr_mask_extractor(
            rois=data,
            method=method,
            iterations=ITERATIONS,
            kernel_radius=KERNELRADIUS,
        )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_hpcr_mask_extraction.__name__,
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
