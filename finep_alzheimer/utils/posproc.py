import logging
import os
from typing import Any, Union

import numpy as np

from finep_alzheimer.posproc.hpcr_image_extraction import hpcr_image_extractor
from finep_alzheimer.posproc.hpcr_mask_extraction import hpcr_mask_extractor
from finep_alzheimer.posproc.rois import RoiStructure, multi_rois_extractor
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


def read_stored_or_files(stored: Any, target_files: str, target_dir: str):
    try:
        for _roi in stored:
            _ = _roi.structure, _roi.hemisphere, _roi.data
        return stored
    # Gets hpcr masks from saved files into hpcr directory
    except Exception:
        output = []
        try:
            for root, _, files in os.walk(target_dir):
                for name in files:
                    if target_files in name:
                        if "left" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            output.append(
                                RoiStructure(
                                    structure=f"hpcr_{target_files}",
                                    hemisphere="left",
                                    data=_roi,
                                )
                            )
                        elif "right" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            output.append(
                                RoiStructure(
                                    structure=f"hpcr_{target_files}",
                                    hemisphere="right",
                                    data=_roi,
                                )
                            )
                        else:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            output.append(
                                RoiStructure(
                                    structure=f"hpcr_{target_files}",
                                    hemisphere="both",
                                    data=_roi,
                                )
                            )

            return output
        except Exception:
            raise FileNotFoundError(
                "No target files found at " f"{target_dir}"
            )
