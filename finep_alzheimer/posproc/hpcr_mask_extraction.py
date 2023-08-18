import logging
from typing import List

import numpy as np
import SimpleITK as sitk

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


def join_rois(rois_list: List[RoiStructure]) -> np.ndarray:
    rois_sum = sum(rois_list)
    return rois_sum


def fill_rois_sum_mask(
    src: np.ndarray, iterations: int = 1, kernel_radius: int = 3
) -> np.ndarray:
    shape = len(src.shape)
    _, img = ndarray_to_sitk(src=src, dtype=sitk.sitkUInt8)
    closing = img
    for _ in range(int(iterations)):
        closing = sitk.BinaryMorphologicalClosing(
            image1=closing, kernelRadius=[int(kernel_radius)] * shape
        )
    closed = sitk_to_ndarray(src=closing)
    return closed


def hpcr_mask_extractor(
    rois: list, iterations: int, kernel_radius: int
) -> np.ndarray:
    output = []
    for hemi, values in rois.items():
        if len(values) > 0 and len(values) < 3:
            logging.warning(
                "To extract white matter from Hippocampus Regions (hpcr) is "
                "needed Hippocampus, entorhinal and parahippocampal cortical "
                f"extractions, only {len(values)} were given"
            )
            continue
        elif len(values) == 0:
            continue

        join = join_rois(rois_list=values)
        fill = fill_rois_sum_mask(
            src=join, iterations=iterations, kernel_radius=kernel_radius
        )
        output.append(
            RoiStructure(structure="hpcr_mask", hemisphere=hemi, data=fill)
        )

    return output
