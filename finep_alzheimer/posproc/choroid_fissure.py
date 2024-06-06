import logging
import os
from typing import Union

import numpy as np

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.dl_model import generate_and_predict, load_model
from finep_alzheimer.utils.nifti import (
    extract_subcortical_region,
    find_first_white_slice,
    find_last_white_slice,
)


def choroid_fissure_extractor(
    src: np.ndarray,
    atlas: str,
    threshold: float,
    hemisphere: Union[str, list],
    model_base_path: str,
):
    """
    Extracts the choroid fissure regions from a 3D image using a trained model.

    Parameters
    ----------
    src : np.ndarray
        The 3D image from which to extract the choroid fissure.
    atlas : str
        Path to the atlas used for extracting the subcortical region.
    threshold : float
        The threshold value used for binary segmentation.
    hemisphere : Union[str, list]
        The hemisphere(s) to process. Can be a single string or a list of
        strings.
    model_base_path : str
        The base path where the model is stored.

    Returns
    -------
    list
        A list of RoiStructure objects containing the choroid fissure regions
        for the specified hemispheres.

    Notes
    -----
    The function extracts the third ventricle from the atlas and identifies the
    relevant slices. It then uses a pre-trained model to segment the choroid
    fissure in the specified hemisphere(s).
    """
    try:
        third_ventricle = extract_subcortical_region(
            data=atlas, label_to_extract=14
        )
        first_slice = find_first_white_slice(third_ventricle) or (128 - 35)
        last_slice = find_last_white_slice(third_ventricle) or (128 + 35)

        rois = []
        for hemis, thresh in zip(hemisphere, threshold):
            result_choroid = np.zeros_like(src)
            modelpath = os.path.join(
                model_base_path,
                f"choroidal_fissure_{hemis.lower()}",
                "unet_train.pth",
            )
            # TODO: Adicionar aqui um validador se o caminho do modelo existe
            model = load_model(modelpath=modelpath)

            for i in range(first_slice + 1, last_slice + 1):
                coronal_slice = src[:, :, i]
                choroid_slice = generate_and_predict(
                    model, coronal_slice, threshold=float(thresh)
                )
                result_choroid[:, :, i] = choroid_slice

            binary_result = (result_choroid > float(thresh)).astype(np.uint8)

            rois.append(
                RoiStructure(
                    structure="choroid-fissure",
                    hemisphere=hemis,
                    data=binary_result,
                )
            )

        return rois

    except Exception as e:
        logging.error(f"Error processing image: {e}")
