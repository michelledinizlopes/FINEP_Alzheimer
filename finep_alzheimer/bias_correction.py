from typing import Union

import numpy as np
import SimpleITK as sitk

from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


def bias_field_correction(
    src: Union[np.ndarray, sitk.Image],
    head_mask: Union[np.ndarray, sitk.Image] = None,
    shrinkFactor: int = 4,
):
    """
    Performs bias field correction on a 3D image.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input 3D image as a NumPy array or SimpleITK Image.
    head_mask : Union[np.ndarray, sitk.Image], optional
        The head mask as a NumPy array or SimpleITK Image. Defaults to None.
    shrinkFactor : int, optional
        The shrink factor for downsampling the image. Defaults to 4.

    Returns
    -------
    np.ndarray
        The bias field corrected image as a NumPy array.
    """
    _, img = ndarray_to_sitk(src=src, dtype=sitk.sitkFloat32)
    transformed = sitk.RescaleIntensity(img, 0, 255)
    if isinstance(head_mask, np.ndarray) or isinstance(head_mask, sitk.Image):
        _, head_mask = ndarray_to_sitk(src=head_mask, dtype=sitk.sitkUInt8)
        head_mask = sitk.RescaleIntensity(head_mask, 0, 255)
    else:
        head_mask = sitk.LiThreshold(img, 0, 1)

    transformed = sitk.Shrink(img, [shrinkFactor] * transformed.GetDimension())
    mask_image = sitk.Shrink(
        head_mask, [shrinkFactor] * transformed.GetDimension()
    )

    bias_corrector = sitk.N4BiasFieldCorrectionImageFilter()

    _ = bias_corrector.Execute(transformed, mask_image)

    log_bias_field = bias_corrector.GetLogBiasFieldAsImage(img)
    corrected_image_full_resolution = img / sitk.Exp(log_bias_field)

    return sitk_to_ndarray(corrected_image_full_resolution)
