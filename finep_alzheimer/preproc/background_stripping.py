from typing import Union

import numpy as np
import SimpleITK as sitk

from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


def background_stripping(
    src: Union[np.ndarray, sitk.Image]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Performs background stripping on a 3D image to separate the
    foreground.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input 3D image as a NumPy array or SimpleITK Image.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing the segmented image and the head mask as
        NumPy arrays.
    """
    raw, img = ndarray_to_sitk(src=src, dtype=sitk.sitkFloat32)
    transformed = sitk.LiThreshold(img, 0, 1)
    transformed = sitk.BinaryMorphologicalClosing(
        image1=transformed, kernelRadius=(3, 3, 3)
    )
    head_mask = sitk.BinaryFillhole(transformed)
    segmented_img = sitk.Mask(image=raw, maskImage=head_mask)

    return sitk_to_ndarray(segmented_img), sitk_to_ndarray(head_mask)
