import logging
import os

import numpy as np
from scipy import ndimage
from skimage.measure import centroid

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.dl_model import generate_and_predict, load_model


def split_segmented_eyes_by_hemisphere(
    src: np.ndarray,
) -> None:
    # Threshold the image to ensure it's binary
    imagem_original = np.where(src > 0.5, 1, 0)
    # Label connected components
    labeled_image, num_labels = ndimage.label(imagem_original)
    # Assuming left and right eyes are the two largest connected components
    # Find the sizes of the connected components
    sizes = ndimage.sum(imagem_original, labeled_image, range(num_labels + 1))
    index_and_volumes = {i: value for i, value in enumerate(sizes)}

    indices = []
    for index, value in index_and_volumes.items():
        if value > 2000 and value < 10000:
            indices.append(index)

    # Get the two largest labels
    eye_label_1, eye_label_2 = indices[:2]
    # Create masks for left and right eyes
    eye_mask = np.where(labeled_image == eye_label_1, 1, 0).astype(np.uint8)
    centroid_mask = centroid(eye_mask)

    if centroid_mask[1] < 128:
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
