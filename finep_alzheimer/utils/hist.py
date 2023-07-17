import cv2
import numpy as np
from skimage.exposure import (
    equalize_hist,
)  # equalize_adapthist,; rescale_intensity,


def equalize_adptive_3D(
    src: np.ndarray,
    clipLimit: float = 0.03,
    tileGridSize: tuple = (8, 8),
    **kwargs
) -> np.ndarray:
    # img = rescale_intensity(image=src, in_range=(-1, 1), out_range=(-1, 1))
    # equalized_data = np.zeros_like(src)
    # for idx in range(src.shape[-1]):
    #     equalized_data[..., idx] = equalize_adapthist(
    #         src[..., idx], clip_limit=clipLimit, **kwargs
    #     )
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
    equalized_data = np.zeros_like(src)
    for idx in range(src.shape[-1]):
        equalized_data[..., idx] = equalize_hist(src[..., idx])

    return equalized_data


def thresh_otsu_3D(src):
    from skimage.filters import threshold_otsu

    thresh = np.zeros_like(src)
    # img = src.copy()
    # for idx in range(src.shape[-1]):
    #     t = threshold_otsu(src[..., idx])
    #     thresh[..., idx] = t
    # img[img > thresh] = 1
    # img[img < thresh] = 0

    # return img
    t = threshold_otsu(src)

    thresh = src > t
    return thresh
