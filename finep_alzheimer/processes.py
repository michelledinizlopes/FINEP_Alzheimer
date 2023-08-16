import logging
import os
from typing import Union

import numpy as np

from finep_alzheimer.posproc.rois import multi_rois_extractor
from finep_alzheimer.preproc import (
    background_stripping,
    bias_field_correction,
    denoise_method,
    run_fastsurfer,
)
from finep_alzheimer.utils import add_suffix_to_filename, get_project_root
from finep_alzheimer.utils.nifti import read_nifti_file, save


class CastError(Exception):
    ...


async def async_save():
    ...


def cast_func(
    stored: Union[np.ndarray, tuple],
    name: str,
    CAST: Union[callable, None] = None,
    SAVE: bool = False,
):
    try:
        if isinstance(stored, tuple):
            result = CAST(*stored)
        else:
            result = CAST(stored)
    except Exception as e:
        logging.critical(f"Error at '{name}' CAST function: {e}")
        raise CastError()
    else:
        return result


def call_background_stripping(
    stored: Union[list, tuple],
    pipeline_settings: dict,
    ENABLED: bool,
    SAVE: bool,
    CAST: Union[None, callable],
    AFFINE: np.ndarray,
):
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
        ...
    return stored


def call_n4_bias_field_correction(
    stored: Union[list, tuple],
    pipeline_settings: dict,
    ENABLED: bool,
    ITERATIONS: int,
    SAVE: bool,
    CAST: Union[None, callable],
    AFFINE: np.ndarray,
):
    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_n4_bias_field_correction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored
    for _ in range(int(ITERATIONS)):
        stored = bias_field_correction(
            src=stored[0], head_mask=stored[1], shrinkFactor=4
        )
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_n4_bias_field_correction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        ...
    return stored


def call_denoise_method(
    stored: np.ndarray,
    pipeline_settings: dict,
    ENABLED: bool,
    METHOD: str,
    PARAMS: dict,
    SAVE: bool,
    CAST: Union[None, callable],
    AFFINE: np.ndarray,
):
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
    stored = denoise_method(src=stored, method=METHOD, **PARAMS)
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
            affine=AFFINE,
            suffix="denoise",
            filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
        )
    return stored


def call_fastsurfer(
    stored: np.ndarray,
    pipeline_settings: dict,
    ENABLED: bool,
    DEVICE: str,
    FREESURFER_LICENSE: dict,
    CAST: Union[None, callable],
    AFFINE: np.ndarray,
):
    if ENABLED:
        FILENAME = pipeline_settings["FILENAME"]
        OUTPUT_PREPROC_DIR = pipeline_settings["OUTPUT_PREPROC_DIR"]
        OUTPUT_SUBJ_DIR = pipeline_settings["OUTPUT_SUBJ_DIR"]
        DSESSION = pipeline_settings["DSESSION"]
        if DEVICE == "gpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer_gpu.sh"
            )

        elif DEVICE == "cpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer.sh"
            )
        run_fastsurfer(
            fastsurfer_script_path=fastsurfer_script_path,
            subject_dir=OUTPUT_PREPROC_DIR,
            output_dir=OUTPUT_SUBJ_DIR,
            t1w_file=add_suffix_to_filename(FILENAME, "denoise"),
            derivatives_dir=f"fs_{DSESSION}",
            fs_license_dir=get_project_root(),
            fs_license_name="FreeSurfer_license.txt",
        )
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_fastsurfer.__name__,
            CAST=CAST,
            SAVE=False,
        )
        stored = result
    return stored


def call_rois_extraction(
    stored: np.ndarray,
    pipeline_settings: dict,
    ENABLED: bool,
    ROIS: Union[str, list],
    HEMISPHERE: Union[str, list],
    SAVE: bool,
    CAST: Union[None, callable],
    AFFINE: np.ndarray,
):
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
        for s in stored:
            print(s.structure, s.hemisphere, s.data.shape)
        # here use only async save for every data present in stored
        # save(
        #     src=stored,
        #     filename=pipeline_settings["FILENAME"],
        #     header=None,
        #     affine=affine,
        #     suffix="denoise",
        #     filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
        # )
    return stored
