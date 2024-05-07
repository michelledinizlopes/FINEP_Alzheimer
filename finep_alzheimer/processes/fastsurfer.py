import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.preproc import run_fastsurfer
from finep_alzheimer.utils import add_suffix_to_filename, get_project_root
from finep_alzheimer.utils.nifti import read_nifti_file
from finep_alzheimer.utils.posproc import cast_func


def call_fastsurfer(
    engine: object,
    ENABLED: bool,
    DEVICE: str,
    FREESURFER_LICENSE: dict,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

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

    img_name = "orig_nu.mgz"
    img_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], img_name)
    hdr, img, affine = read_nifti_file(
        src=img_path,
        return_affine=True,
    )

    engine.affine = affine
    stored = img

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_fastsurfer.__name__,
            CAST=CAST,
            SAVE=False,
        )
        stored = result
    return stored
