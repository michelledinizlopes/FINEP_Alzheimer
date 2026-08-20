import asyncio
import logging
import os
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.stats import norm
from sklearn.mixture import GaussianMixture as GMM

from finep_alzheimer.core.logger import logger_call
from finep_alzheimer.posproc.hpcr_mask_extraction import (
    FillMethod,
    fill_mask,
)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a mask containing only the largest connected component."""
    binary = (mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary
    labels, n = ndimage.label(binary)
    if n <= 1:
        return binary
    sizes = np.bincount(labels.ravel())
    largest_label = int(np.argmax(sizes[1:]) + 1)
    return (labels == largest_label).astype(np.uint8)


def postprocess_tissue_mask(
    mask: np.ndarray,
    method: FillMethod = FillMethod.CLOSING,
    *,
    kernel_radius: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Largest connected component → fill internal holes.

    CCA first removes isolated noise so that the subsequent fill does not
    absorb small holes around it into the main component.
    """
    largest = keep_largest_component(mask)
    return fill_mask(
        largest,
        method=method,
        kernel_radius=kernel_radius,
        iterations=iterations,
    )


@logger_call(log_level=logging.DEBUG)
async def plot_gmm_histogram(
    means: np.ndarray,
    weights: np.ndarray,
    covars: np.ndarray,
    x_axis: np.ndarray,
    only_save: bool = True,
    hemisphere: Union[str, None] = None,
    output_dir: Union[str, None] = None,
) -> None:
    """
    Plot a Gaussian mixture model histogram.

    This function plots a histogram along with Gaussian mixture model curves
    based on the provided means, weights, and covariances.

    Parameters
    ----------
    means : np.ndarray
        Means of the Gaussian mixture model components.
    weights : np.ndarray
        Weights of the Gaussian mixture model components.
    covars : np.ndarray
        Covariances of the Gaussian mixture model components.
    x_axis : np.ndarray
        The x-axis values.
    only_save : bool, optional
        Whether to only save the plot without displaying it, by default True.
    hemisphere : Union[str, None], optional
        The hemisphere of the white matter region, by default None.
    output_dir : Union[str, None], optional
        The directory to save the plot, by default None.

    Returns
    -------
    None

    Notes
    -----
    - The function plots a histogram along with Gaussian mixture model curves
      based on the provided means, weights, and covariances.
    - If only_save is True, the plot is saved as an image file; otherwise, it is
      displayed.
    - If output_dir is provided, the plot is saved in the specified directory.
    """
    # Histogram plot
    plt.figure(figsize=(10, 5))
    plt.hist(
        x_axis,
        bins=256,
        histtype="bar",
        density=True,
        ec="red",
        alpha=0.5,
        range=(1, 155),
    )
    plt.xticks([i for i in range(0, 256, 10)])

    # Gaussians plot
    colors = ["red", "green", "blue", "pink", "purple"]
    for i, color in enumerate(colors[: len(means)]):
        plt.plot(
            x_axis,
            weights[i]
            * norm.pdf(x_axis, means[i], np.sqrt(covars[0])).ravel(),
            c=color,
        )
    plt.grid()
    if hemisphere:
        plt.title(f"Hippocampus region, {hemisphere.lower()} white matter")
    else:
        plt.title("Hippocampus region white matter")
    if only_save:
        if not output_dir:
            plt.savefig(f"gmm_clustering_{hemisphere}.jpg")
            plt.close()
        else:
            plt.savefig(
                os.path.join(output_dir, f"gmm_clustering_{hemisphere}.jpg")
            )
            plt.close()
        return
    plt.show()


def calc_gaussian_intersection(means, weights, covars, x_axis):
    """
    Calculate the intersection points of Gaussian distributions.

    This function calculates the intersection points of Gaussian distributions
    based on their means, weights, and covariances.

    Parameters
    ----------
    means : np.ndarray
        Means of the Gaussian distributions.
    weights : np.ndarray
        Weights of the Gaussian distributions.
    covars : np.ndarray
        Covariances of the Gaussian distributions.
    x_axis : np.ndarray
        The x-axis values.

    Returns
    -------
    inters1 : np.ndarray
        The intersection points between the Gaussian distributions with the
        minimum and median means.
    inters2 : np.ndarray
        The intersection points between the Gaussian distributions with the
        median and maximum means.

    Notes
    -----
    - The function calculates the intersection points of Gaussian distributions
      based on their means, weights, and covariances.
    """
    max_mean_id = np.where(means == np.amax(means))[0]
    min_mean_id = np.where(means == np.amin(means))[0]
    median_mean_id = [
        i for i in (0, 1, 2) if i not in (max_mean_id, min_mean_id)
    ]

    interseccao1 = (
        np.argwhere(
            np.diff(
                np.sign(
                    weights[min_mean_id]
                    * norm.pdf(
                        x_axis, means[min_mean_id], np.sqrt(covars[0])
                    ).ravel()
                    - weights[median_mean_id]
                    * norm.pdf(
                        x_axis, means[median_mean_id], np.sqrt(covars[0])
                    ).ravel()
                )
            )
            != 0
        ).reshape(-1)
        + 1
    )

    interseccao2 = (
        np.argwhere(
            np.diff(
                np.sign(
                    weights[median_mean_id]
                    * norm.pdf(
                        x_axis, means[median_mean_id], np.sqrt(covars[0])
                    ).ravel()
                    - weights[max_mean_id]
                    * norm.pdf(
                        x_axis, means[max_mean_id], np.sqrt(covars[0])
                    ).ravel()
                )
            )
            != 0
        ).reshape(-1)
        + 1
    )

    inters1 = x_axis[interseccao1]
    inters2 = x_axis[interseccao2]

    return inters1, inters2


@logger_call()
def gmm_segmentation(src: np.ndarray):
    """
    Perform Gaussian Mixture Model (GMM) segmentation on the input image.

    This function performs Gaussian Mixture Model (GMM) segmentation on the input
    image, extracting parameters such as means, weights, covariances, and x-axis
    values.

    Parameters
    ----------
    src : np.ndarray
        The input image data.

    Returns
    -------
    params : dict
        A dictionary containing the extracted parameters:
        - 'means' : np.ndarray
            Means of the Gaussian distributions.
        - 'weights' : np.ndarray
            Weights of the Gaussian distributions.
        - 'covars' : np.ndarray
            Covariances of the Gaussian distributions.
        - 'x_axis' : np.ndarray
            The x-axis values.

    Notes
    -----
    - This function performs Gaussian Mixture Model (GMM) segmentation on the input
      image to extract parameters such as means, weights, covariances, and x-axis
      values.
    """
    zero_mask = src != 0
    clean_img = src[zero_mask]

    g = GMM(n_components=3, covariance_type="tied", tol=0.001)
    g.fit(clean_img.reshape(-1, 1))
    weights = g.weights_
    means = g.means_
    covars = g.covariances_

    logging.debug(f"Means: {means}\nCovariances: {covars}\nWeights: {weights}")

    x_axis = src.flatten()
    x_axis = np.sort(x_axis)

    params = {
        "means": means,
        "weights": weights,
        "covars": covars,
        "x_axis": x_axis,
    }
    return params


@logger_call()
def extract_wm_from_hpcr(
    src: np.ndarray,
    means: np.ndarray,
    weights: np.ndarray,
    covars: np.ndarray,
    x_axis: np.ndarray,
) -> np.ndarray:
    """
    Extract white matter from hippocampus region based on GMM parameters.

    This function extracts white matter from the hippocampus region based on the
    Gaussian Mixture Model (GMM) parameters such as means, weights, covariances,
    and x-axis values.

    Parameters
    ----------
    src : np.ndarray
        The input image data.
    means : np.ndarray
        Means of the Gaussian distributions.
    weights : np.ndarray
        Weights of the Gaussian distributions.
    covars : np.ndarray
        Covariances of the Gaussian distributions.
    x_axis : np.ndarray
        The x-axis values.

    Returns
    -------
    thresholded_image : np.ndarray
        The thresholded image containing white matter extracted from the
        hippocampus region.
    b_mask : np.ndarray
        The binary mask indicating the extracted white matter region.

    Notes
    -----
    - This function extracts white matter from the hippocampus region based on the
      Gaussian Mixture Model (GMM) parameters such as means, weights, covariances,
      and x-axis values.
    """
    inter1, inter2 = calc_gaussian_intersection(
        means=means, weights=weights, covars=covars, x_axis=x_axis
    )

    b_mask = src >= inter2

    thresholded_image = src * b_mask

    return thresholded_image, b_mask


@logger_call()
def wm_hpcr_noise_cleanup(
    src: np.ndarray,
    method: FillMethod = FillMethod.CLOSING,
    kernel_radius: int = 3,
    iterations: int = 1,
):
    """
    Clean up noise from the white matter extracted from the hippocampus region.

    Keeps the largest connected component, then fills internal holes via
    ``method`` (closing or topological fill).
    """
    return postprocess_tissue_mask(
        src,
        method=method,
        kernel_radius=kernel_radius,
        iterations=iterations,
    )


def hpcr_wm_extractor(
    src: list,
    save_hist: bool,
    output_dir: str,
    method: FillMethod = FillMethod.CLOSING,
    kernel_radius: int = 3,
    iterations: int = 1,
) -> list:
    """
    Extract white matter from hippocampus region and perform noise cleanup.

    This function extracts white matter from hippocampus region (HPCR) images,
    performs Gaussian Mixture Model (GMM) segmentation, extracts white matter
    from the HPCR, and cleans up noise.

    Parameters
    ----------
    src : list
        List of HPCR images.
    save_hist : bool
        Whether to save histogram plots.
    output_dir : str
        Directory to save histogram plots.

    Returns
    -------
    list
        List of processed HPCR images with white matter extracted and noise cleaned.

    Notes
    -----
    - This function extracts white matter from hippocampus region (HPCR) images,
      performs Gaussian Mixture Model (GMM) segmentation, extracts white matter
      from the HPCR, and cleans up noise.
    """
    for i, hpcr in enumerate(src):
        # Perform Gaussian Mixture Model (GMM) segmentation
        params = gmm_segmentation(src=hpcr.data)
        # Extract white matter from hippocampus region (HPCR)
        img, _ = extract_wm_from_hpcr(src=hpcr.data, **params)
        # Perform noise cleanup (largest CC + fill)
        data = wm_hpcr_noise_cleanup(
            img,
            method=method,
            kernel_radius=kernel_radius,
            iterations=iterations,
        )

        # Update HPCR image with white matter extracted and noise cleaned
        src[i].structure, src[i].data = "hpcr_wm", data

        # Save histogram plots if specified
        if save_hist:
            asyncio.run(
                plot_gmm_histogram(
                    **params,
                    hemisphere=hpcr.hemisphere,
                    output_dir=output_dir,
                )
            )

    return src
