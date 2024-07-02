import logging
from typing import List

import numpy as np
import SimpleITK as sitk

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


def join_rois(rois_list: List[RoiStructure]) -> np.ndarray:
    """
    Join multiple ROIs into a single ROI.

    This function takes a list of ROIs and combines them into a single ROI.

    Parameters
    ----------
    rois_list : List[RoiStructure]
        List of ROIs to be joined.

    Returns
    -------
    np.ndarray
        Combined ROI data.

    Notes
    -----
    - This function joins multiple ROIs into a single ROI by summing their data.

    """
    rois_sum = sum(rois_list)
    return rois_sum


def fill_rois_sum_mask(
    src: np.ndarray, iterations: int = 1, kernel_radius: int = 3
) -> np.ndarray:
    """
    Apply binary morphological closing to fill gaps in a sum of ROIs mask.

    This function performs binary morphological closing on a given source image
    for a specified number of iterations and with a specified kernel radius.

    Parameters
    ----------
    src : np.ndarray
        Source image (sum of ROIs) to be processed.
    iterations : int, optional
        Number of iterations to perform closing, by default 1.
    kernel_radius : int, optional
        Radius of the morphological kernel, by default 3.

    Returns
    -------
    np.ndarray
        Processed image with gaps filled.

    Notes
    -----
    - This function converts the input ndarray to a SimpleITK image, applies
      binary morphological closing, and converts it back to a numpy array.
    """
    shape = len(src.shape)
    _, img = ndarray_to_sitk(src=src, dtype=sitk.sitkUInt8)
    closing = img
    for _ in range(iterations):
        closing = sitk.BinaryMorphologicalClosing(
            image1=closing, kernelRadius=[kernel_radius] * shape
        )
    closed = sitk_to_ndarray(src=closing)
    return closed


def hpcr_mask_extractor(
    rois: list, iterations: int, kernel_radius: int
) -> np.ndarray:
    """
    Extract white matter masks from Hippocampus Regions (hpcr).

    This function takes a list of ROIs and applies a series of operations to extract
    white matter masks, including joining ROIs, filling gaps using morphological closing,
    and creating the final mask structures.

    Parameters
    ----------
    rois : list
        A list of ROIs for each hemisphere.
    iterations : int
        Number of iterations to perform morphological closing.
    kernel_radius : int
        Radius of the morphological kernel.

    Returns
    -------
    list
        A list of RoiStructure instances with the extracted white matter masks.
    """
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
            src=join,
            iterations=int(iterations),
            kernel_radius=int(kernel_radius),
        )
        output.append(
            RoiStructure(structure="hpcr_mask", hemisphere=hemi, data=fill)
        )

    return output
