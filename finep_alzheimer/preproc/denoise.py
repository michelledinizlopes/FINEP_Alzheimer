from typing import Any, Literal

import numpy as np
from skimage.restoration import (
    denoise_bilateral,
    denoise_tv_chambolle,
    denoise_wavelet,
)


def tv_chambolle(
    img: np.ndarray,
    weight: float = 0.06,
    channel_axis: int = -1,
    **kwargs: Any,
) -> np.ndarray:
    """
    Applies total variation denoising using the Chambolle method.

    Parameters
    ----------
    img : np.ndarray
        The input image.
    weight : float, optional
        The weight parameter of the denoising algorithm. Defaults to 0.06.
    channel_axis : int, optional
        The axis corresponding to the color channels. Defaults to -1.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    np.ndarray
        The denoised image.
    """
    tv = denoise_tv_chambolle(
        image=img, weight=weight, channel_axis=channel_axis, **kwargs
    )
    return tv


def bilateral(
    img: np.ndarray,
    sigma_color: float = 0.05,
    sigma_spatial: float = 15,
    channel_axis: int = -1,
    **kwargs: Any,
) -> np.ndarray:
    """
    Applies bilateral denoising.

    Parameters
    ----------
    img : np.ndarray
        The input image.
    sigma_color : float, optional
        Standard deviation of the color space. Defaults to 0.05.
    sigma_spatial : float, optional
        Standard deviation of the spatial space. Defaults to 15.
    channel_axis : int, optional
        The axis corresponding to the color channels. Defaults to -1.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    np.ndarray
        The denoised image.
    """
    blt = denoise_bilateral(
        img,
        sigma_color=sigma_color,
        sigma_spatial=sigma_spatial,
        channel_axis=channel_axis,
        **kwargs,
    )
    return blt


def wavelet(
    img: np.ndarray,
    channel_axis: int = -1,
    rescale_sigma: bool = True,
    **kwargs: Any,
) -> np.ndarray:
    """
    Applies wavelet denoising.

    Parameters
    ----------
    img : np.ndarray
        The input image.
    channel_axis : int, optional
        The axis corresponding to the color channels. Defaults to -1.
    rescale_sigma : bool, optional
        Whether to rescale the standard deviation with the wavelet.
        Defaults to True.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    np.ndarray
        The denoised image.
    """
    wlt = denoise_wavelet(
        img, channel_axis=channel_axis, rescale_sigma=True, **kwargs
    )

    return wlt


def denoise_method(
    src,
    method: Literal["tv", "bilateral", "wavelet"] = "tv",
    *args,
    **kwargs,
):
    """
    Applies a denoising method to the input image.

    Parameters
    ----------
    src : np.ndarray
        The input image.
    method : Literal["tv", "bilateral", "wavelet"], optional
        The denoising method to apply. Defaults to "tv".
    *args : Any
        Additional positional arguments.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    np.ndarray
        The denoised image.
    """
    return {
        "tv": tv_chambolle,
        "bilateral": bilateral,
        "wavelet": wavelet,
    }[
        method
    ](src, *args, **kwargs)
