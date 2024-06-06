from copy import deepcopy

import numpy as np


def hpcr_image_extractor(src: np.ndarray, masks: list) -> np.ndarray:
    """
    Extracts specific regions from an image using provided masks.

    This function takes an original image and a list of masks, applies each mask
    to the original image to isolate the specified regions, and updates the
    corresponding mask structures.

    Parameters
    ----------
    src : np.ndarray
        The original image from which regions are to be extracted.
    masks : list
        A list of RoiStructure instances containing the masks.

    Returns
    -------
    list
        The list of RoiStructure instances updated with the isolated image regions.
    """
    orig = deepcopy(src)
    for i, _mask in enumerate(masks):
        mask = _mask.data
        isolated = orig * mask
        masks[i].structure, masks[i].data = "hpcr_image", isolated

    return masks
