import asyncio
import logging
import os
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy.stats import norm
from sklearn.mixture import GaussianMixture as GMM

from finep_alzheimer.core.logger import logger_call
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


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
    inter1, inter2 = calc_gaussian_intersection(
        means=means, weights=weights, covars=covars, x_axis=x_axis
    )

    b_mask = src >= inter2

    thresholded_image = src * b_mask

    return thresholded_image, b_mask


def wm_hpcr_noise_cleanup(src: np.ndarray):
    # Convert the float image to a binary image with integer pixel type
    src[src > 0] = 1
    _, img = ndarray_to_sitk(src=src, dtype=sitk.sitkUInt8)
    # Step 2: Connected Component Analysis
    label_cc = sitk.ConnectedComponent(img)
    # Step 3: Relabel components based on size
    label_shape_stats = sitk.LabelShapeStatisticsImageFilter()
    label_shape_stats.Execute(label_cc)

    relabel_filter = sitk.RelabelComponentImageFilter()
    # Remove all objects with size < 1 voxel (isolate points)
    relabel_filter.SetMinimumObjectSize(1)
    cleaned_image = relabel_filter.Execute(label_cc)
    binary_cleaned_image = sitk.BinaryThreshold(
        cleaned_image,
        lowerThreshold=1,
        upperThreshold=1,
        insideValue=1,
        outsideValue=0,
    )

    final_img = sitk_to_ndarray(binary_cleaned_image)
    return final_img


def hpcr_wm_extractor(
    src: list, save_hist: bool, output_dir: str
) -> np.ndarray:
    for i, hpcr in enumerate(src):
        params = gmm_segmentation(src=hpcr.data)
        img, _ = extract_wm_from_hpcr(src=hpcr.data, **params)

        data = wm_hpcr_noise_cleanup(img)

        src[i].structure, src[i].data = "hpcr_wm", data

        if save_hist:
            asyncio.run(
                plot_gmm_histogram(
                    **params,
                    hemisphere=hpcr.hemisphere,
                    output_dir=output_dir,
                )
            )

    return src
