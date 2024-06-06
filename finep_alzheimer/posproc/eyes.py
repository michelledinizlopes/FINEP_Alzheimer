import logging
import os

import numpy as np
from scipy import ndimage
from skimage.measure import centroid

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.dl_model import generate_and_predict, load_model


def split_segmented_eyes_by_hemisphere(src: np.ndarray) -> tuple:
    """
    Splits a segmented image of eyes into separate masks for the left and right eyes.

    This function thresholds the input image to binary, labels connected components,
    and identifies the two largest components assumed to be the left and right eyes.
    It then determines which component is the left eye and which is the right based
    on their centroids.

    Parameters
    ----------
    src : np.ndarray
        The input segmented image containing the eyes.

    Returns
    -------
    tuple
        A tuple containing the masks for the right and left eyes respectively.
    """
    # Threshold the image to ensure it's binary
    imagem_original = np.where(src > 0.5, 1, 0)
    # Label connected components
    labeled_image, num_labels = ndimage.label(imagem_original)
    # Find the sizes of the connected components
    sizes = ndimage.sum(imagem_original, labeled_image, range(num_labels + 1))
    index_and_volumes = {i: value for i, value in enumerate(sizes)}

    indices = [
        index
        for index, value in index_and_volumes.items()
        if 2000 < value < 10000
    ]

    # Ensure there are at least two components
    if len(indices) < 2:
        raise ValueError(
            "Not enough components found within the specified size range."
        )

    # Get the two largest labels
    eye_label_1, eye_label_2 = indices[:2]

    # Create masks for left and right eyes
    eye_mask = np.where(labeled_image == eye_label_1, 1, 0).astype(np.uint8)
    centroid_mask = centroid(eye_mask)

    if centroid_mask[1] < src.shape[1] // 2:
        left_eye_mask = eye_mask
        right_eye_mask = np.where(labeled_image == eye_label_2, 1, 0).astype(
            np.uint8
        )
    else:
        right_eye_mask = eye_mask
        left_eye_mask = np.where(labeled_image == eye_label_2, 1, 0).astype(
            np.uint8
        )

    return right_eye_mask, left_eye_mask


def eyes_extractor(
    src: np.ndarray,
    threshold: float,
    model_base_path: str,
):
    """
    Extracts eye regions from a 3D image using a pre-trained model.

    Parameters
    ----------
    src : np.ndarray
        The 3D image from which to extract eye regions.
    threshold : float
        The threshold value for binary segmentation.
    model_base_path : str
        The base path to the directory containing the pre-trained model.

    Returns
    -------
    list
        A list of `RoiStructure` objects, each representing an extracted eye
        region.

    Notes
    -----
    The function loads a pre-trained UNet model and uses it to predict the
    segmentation mask for the eye regions. It then splits the segmented eyes
    into left and right hemispheres and returns the corresponding masks.

    Raises
    ------
    Exception
        If there is an error during the processing of the image.
    """
    try:
        modelpath = os.path.join(
            model_base_path,
            "eye_both",
            "unet_train.pth",
        )
        # TODO: Adicionar aqui um validador se o caminho do modelo existe
        model = load_model(modelpath=modelpath)

        rois = []
        result_eyes = np.zeros_like(src)
        for i in range(src.shape[2]):
            eyes_slice = src[:, :, i]
            coronal_slice_mask_eye = generate_and_predict(
                model, eyes_slice, threshold=float(threshold)
            )
            result_eyes[:, :, i] = coronal_slice_mask_eye

        binary_result = (result_eyes > float(threshold)).astype(np.uint8)

        hemispheres = ["right", "left"]
        eyes_masks = split_segmented_eyes_by_hemisphere(
            src=binary_result,
        )

        for hemis, mask in zip(hemispheres, eyes_masks):
            rois.append(
                RoiStructure(
                    structure="eye",
                    hemisphere=hemis,
                    data=mask,
                )
            )

        return rois

    except Exception as e:
        logging.error(f"Error processing image: {e}")
