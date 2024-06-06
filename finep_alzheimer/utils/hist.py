import cv2
import numpy as np
from skimage.exposure import equalize_hist


def equalize_adptive_3D(
    src: np.ndarray,
    clipLimit: float = 0.03,
    tileGridSize: tuple = (8, 8),
    **kwargs
) -> np.ndarray:
    """
    Apply adaptive histogram equalization to a 3D image.

    This function performs adaptive histogram equalization on each slice of a
    3D image using Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Each slice is normalized before applying CLAHE.

    Parameters
    ----------
    src : np.ndarray
        The source 3D image array to be equalized.
    clipLimit : float, optional
        Threshold for contrast limiting. Default is 0.03.
    tileGridSize : tuple, optional
        Size of the grid for histogram equalization. Input as (tile_width,
        tile_height). Default is (8, 8).
    **kwargs
        Additional keyword arguments.

    Returns
    -------
    np.ndarray
        The equalized 3D image array.

    Notes
    -----
    - Each slice of the 3D image is normalized to the range [0, 255] before
      applying CLAHE.
    - The output image has the same shape as the input image, with each slice
      equalized.
    """
    equalized_data = np.zeros_like(src)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    for idx in range(src.shape[-1]):
        img = cv2.normalize(
            src[..., idx],
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
            dtype=cv2.CV_32F,
        )
        img = img.astype(np.uint8)
        equalized_data[..., idx] = clahe.apply(img).astype(np.float64)

    return equalized_data


def equalize_hist_3D(src: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to a 3D image.

    This function performs histogram equalization on each slice of a 3D image.
    Histogram equalization enhances the contrast of images by transforming the
    values in an intensity image so that the histogram of the output image
    approximately matches a specified histogram.

    Parameters
    ----------
    src : np.ndarray
        The source 3D image array to be equalized.

    Returns
    -------
    np.ndarray
        The equalized 3D image array.

    Notes
    -----
    - Each slice of the 3D image is individually equalized using histogram
      equalization.
    - The output image has the same shape as the input image, with each slice
      equalized.
    """
    equalized_data = np.zeros_like(src)
    for idx in range(src.shape[-1]):
        equalized_data[..., idx] = equalize_hist(src[..., idx])

    return equalized_data


def thresh_otsu_3D(src):
    """
    Apply Otsu's thresholding to a 3D image.

    This function applies Otsu's thresholding method to each slice of a 3D image
    to separate foreground from background.

    Parameters
    ----------
    src : np.ndarray
        The source 3D image array to be thresholded.

    Returns
    -------
    np.ndarray
        The thresholded 3D image array.

    Notes
    -----
    - Otsu's thresholding method automatically calculates the threshold value
      to separate foreground from background based on the intensity histogram
      of each slice of the 3D image.
    - The output image has the same shape as the input image, with each slice
      thresholded.
    """
    from skimage.filters import threshold_otsu

    thresh = np.zeros_like(src)
    t = threshold_otsu(src)
    thresh = src > t

    return thresh
