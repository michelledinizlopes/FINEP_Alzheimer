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
    """
    Plot a histogram overlaid with Gaussian mixture model components.

    This function plots a histogram of the input data overlaid with Gaussian
    mixture model (GMM) components. It optionally saves the plot as an image
    file.

    Parameters
    ----------
    means : np.ndarray
        Array containing the means of the GMM components.
    weights : np.ndarray
        Array containing the weights of the GMM components.
    covars : np.ndarray
        Array containing the covariances of the GMM components.
    x_axis : np.ndarray
        Array representing the x-axis values for the histogram.
    only_save : bool, optional
        Flag indicating whether to only save the plot without displaying it,
        by default True.
    hemisphere : str or None, optional
        Hemisphere label for the plot title, by default None.
    output_dir : str or None, optional
        Output directory for saving the plot image file, by default None.

    Returns
    -------
    None

    Notes
    -----
    - The function plots a histogram of the input data using 256 bins.
    - Each GMM component is represented as a Gaussian curve overlaid on the
      histogram.
    - If only_save is True, the plot is saved as an image file. Otherwise, it
      is displayed.
    - The `logger_call` decorator is assumed to handle logging for the
      function call.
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


@logger_call()
def gmm_segmentation(src: np.ndarray):
    """
    Perform Gaussian mixture model (GMM) segmentation on a 3D numpy array.

    This function performs GMM segmentation on a 3D numpy array, extracting
    clean image data by removing zero values, fitting a GMM with three
    components to the clean data, and returning the parameters of the GMM
    model.

    Parameters
    ----------
    src : np.ndarray
        The source 3D numpy array for segmentation.

    Returns
    -------
    dict
        A dictionary containing the parameters of the fitted GMM model:
        - 'means': Array containing the means of the GMM components.
        - 'weights': Array containing the weights of the GMM components.
        - 'covars': Array containing the covariances of the GMM components.
        - 'x_axis': Sorted array representing the x-axis values for the
          segmentation.

    Notes
    -----
    - Clean image data is extracted by removing zero values from the source
      array.
    - The GMM model is fitted to the clean image data with three components
      and tied covariance type.
    - Logging is used to debug the means, covariances, and weights of the
      GMM components.
    - The sorted x-axis values of the source array are returned for
      visualization purposes.
    - The `logger_call` decorator is assumed to handle logging for the
      function call.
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
    Extract white matter from hippocampus region based on Gaussian mixture model.

    This function extracts white matter from the hippocampus region of a
    3D numpy array based on the intersection of Gaussian mixture model (GMM)
    components. It calculates the intersection of GMM components, thresholds
    the source array based on the calculated intersection, and returns the
    thresholded image along with a binary mask.

    Parameters
    ----------
    src : np.ndarray
        The source 3D numpy array representing the hippocampus region.
    means : np.ndarray
        Array containing the means of the GMM components.
    weights : np.ndarray
        Array containing the weights of the GMM components.
    covars : np.ndarray
        Array containing the covariances of the GMM components.
    x_axis : np.ndarray
        Array representing the x-axis values for segmentation.

    Returns
    -------
    tuple
        A tuple containing:
        - np.ndarray: The thresholded image containing extracted white matter.
        - np.ndarray: The binary mask indicating the white matter regions.

    Notes
    -----
    - The function calculates the intersection of GMM components using the
      `calc_gaussian_intersection` function.
    - Thresholding is performed on the source array based on the calculated
      intersection to extract white matter.
    - Volume of the extracted white matter is calculated by summing the
      non-zero elements and multiplying by the voxel dimensions.
    - The `logger_call` decorator is assumed to handle logging for the
      function call.
    """
    inter1, inter2 = calc_gaussian_intersection(
        means=means, weights=weights, covars=covars, x_axis=x_axis
    )

    b_mask = src >= inter2

    thresholded_image = src * b_mask

    volume = np.sum(thresholded_image != 0) * np.prod((1, 1, 1))

    return thresholded_image, b_mask


@logger_call()
def wm_hpcr_noise_cleanup(src: np.ndarray):
    """
    Clean up noise in white matter extracted from hippocampus region.

    This function performs noise cleanup on the extracted white matter from
    the hippocampus region. It first converts the floating-point image to a
    binary image with integer pixel type, then performs connected component
    analysis (CCA) to label connected regions, and finally removes small
    objects based on size criteria.

    Parameters
    ----------
    src : np.ndarray
        The source 3D numpy array representing the extracted white matter.

    Returns
    -------
    np.ndarray
        The cleaned binary image of the white matter after noise cleanup.

    Notes
    -----
    - The input image is converted to a binary image with integer pixel type
      where non-zero values are set to 1.
    - Connected component analysis (CCA) is performed to label connected
      regions in the binary image.
    - Small objects, such as isolated points, are removed based on size
      criteria using a minimum object size of 1 voxel.
    - The `logger_call` decorator is assumed to handle logging for the
      function call.
    """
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
