import logging
from enum import Enum
from typing import List

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


class FillMethod(str, Enum):
    """Strategies to close internal holes in a binary mask."""

    FILL_HOLES = "fill_holes"
    CLOSING = "closing"


def fill_mask(
    mask: np.ndarray,
    method: FillMethod = FillMethod.CLOSING,
    *,
    kernel_radius: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """
    Fill internal holes of a binary mask.

    FILL_HOLES uses ``scipy.ndimage.binary_fill_holes`` — a topological flood
    fill that leaves the external border untouched. CLOSING uses
    ``SimpleITK.BinaryMorphologicalClosing`` (dilate + erode), which can grow
    the external border by ``kernel_radius`` voxels per iteration.
    """
    if method is FillMethod.FILL_HOLES:
        filled = ndimage.binary_fill_holes(mask.astype(bool))
        return filled.astype(np.uint8)

    if method is FillMethod.CLOSING:
        _, img = ndarray_to_sitk(
            src=mask.astype(np.uint8), dtype=sitk.sitkUInt8
        )
        result = img
        for _ in range(iterations):
            result = sitk.BinaryMorphologicalClosing(
                image1=result, kernelRadius=[kernel_radius] * mask.ndim
            )
        return sitk_to_ndarray(src=result).astype(np.uint8)

    raise ValueError(f"Unknown FillMethod: {method}")


def join_rois(rois_list: List[RoiStructure]) -> np.ndarray:
    """
    Join multiple ROIs into a single ROI by summing their data.
    """
    rois_sum = sum(rois_list)
    return rois_sum


def fill_rois_sum_mask(
    src: np.ndarray,
    method: FillMethod = FillMethod.CLOSING,
    iterations: int = 1,
    kernel_radius: int = 3,
) -> np.ndarray:
    """
    Binarize the joined ROIs and fill internal holes using ``method``.

    The input is binarized first because ``BinaryMorphologicalClosing`` uses
    ``foregroundValue=1.0`` by default — any voxel where ROIs overlap (sum > 1)
    would otherwise be treated as background.
    """
    binary = (src > 0).astype(np.uint8)
    return fill_mask(
        binary,
        method=method,
        kernel_radius=kernel_radius,
        iterations=iterations,
    )


def hpcr_mask_extractor(
    rois: list,
    method: FillMethod = FillMethod.CLOSING,
    iterations: int = 1,
    kernel_radius: int = 3,
) -> list:
    """
    Build the HPCR mask for each hemisphere.

    Joins Hippocampus + entorhinal + parahippocampal ROIs and closes their
    internal holes via ``method``.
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
            method=method,
            iterations=int(iterations),
            kernel_radius=int(kernel_radius),
        )
        output.append(
            RoiStructure(structure="hpcr_mask", hemisphere=hemi, data=fill)
        )

    return output
