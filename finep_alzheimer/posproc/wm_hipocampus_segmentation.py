import logging
import os
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy.stats import norm
from sklearn.mixture import GaussianMixture as GMM

from finep_alzheimer.core.logger import logger_call, setup_logger
from finep_alzheimer.posproc.mass_parcelation import (
    calc_gaussian_intersection,
    clahe_threshold,
)
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


@logger_call(log_level=logging.DEBUG)
def plot_gmm_histogram(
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

    volume = np.sum(thresholded_image != 0) * np.prod((1, 1, 1))

    return thresholded_image, b_mask


@logger_call()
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
    # closed = sitk.BinaryMorphologicalClosing(
    #     image1=binary_cleaned_image,
    #     kernelRadius=(3, 3, 3),
    # )

    # final_img = sitk_to_ndarray(closed)
    final_img = sitk_to_ndarray(binary_cleaned_image)
    return final_img


if __name__ == "__main__":
    import nibabel as nib

    setup_logger(filename="logger.log")
    output_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/"
        "data/output/sub-OAS30007/fs_d0061/mri/hpcr"
    )
    uncus_raw_data = nib.load(
        os.path.join(output_dir, "hpc_region_right.nii.gz")
    )
    affine = uncus_raw_data.affine
    uncus_raw = uncus_raw_data.get_fdata()

    img_raw_data = nib.load(
        (
            "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/"
            "data/output/sub-OAS30007/fs_d0061/mri/orig_nu.nii.gz"
        )
    )
    img_raw = img_raw_data.get_fdata()

    isolated = img_raw * uncus_raw

    # for i in range(5):
    #     clahe = clahe_threshold(src=isolated)

    # isolated[isolated > 0] = 1

    # applyed = clahe * isolated

    params = gmm_segmentation(src=isolated)
    plot_gmm_histogram(
        **params,
        hemisphere="right",
        output_dir=output_dir,
    )
    img, mask = extract_wm_from_hpcr(src=isolated, **params)

    final = wm_hpcr_noise_cleanup(img)

    nifti = nib.Nifti1Image(dataobj=final, affine=affine)

    nib.save(
        img=nifti,
        filename=(
            "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/"
            "notebooks/data/output/sub-OAS30007/fs_d0061/mri/hpcr/"
            "hpcr_wm_segmentation_right_01.nii.gz"
        ),
    )
