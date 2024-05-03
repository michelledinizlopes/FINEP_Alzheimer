import logging
import os
from typing import Union

import cv2
import numpy as np
import torch

from finep_alzheimer.posproc.rois import RoiStructure
from finep_alzheimer.utils.nifti import (
    find_first_white_slice,
    find_last_white_slice,
)


def extract_subcortical_region(data, label_to_extract):

    # Create a mask for the desired label
    mask = data == label_to_extract

    # Apply the mask to extract the desired region
    extracted_region = np.zeros_like(data)
    extracted_region[mask] = data[mask]

    return extracted_region


def generate_and_predict(model, slice_data, threshold):
    model.eval()
    with torch.no_grad():
        try:
            slice_data = np.uint8(255 * (slice_data / np.max(slice_data)))
            image = cv2.cvtColor(slice_data, cv2.COLOR_GRAY2RGB)
            image = image.astype("float32") / 255
            image = cv2.resize(image, (256, 256))
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
            image = torch.from_numpy(image).to("cpu")

            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()

            pred_mask = pred_mask > threshold
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))

            return pred_mask

        except Exception as e:
            print(f"Error processing image: {e}")


def load_model(modelpath: str):
    model = torch.load(modelpath, map_location=torch.device("cpu"))

    return model


def choroid_fissure_extractor(
    src: np.ndarray,
    atlas: str,
    threshold: float,
    hemisphere: Union[str, list],
    model_base_path: str,
):
    try:
        third_ventricle = extract_subcortical_region(
            data=atlas, label_to_extract=14
        )
        first_slice = find_first_white_slice(third_ventricle) or (128 - 35)
        last_slice = find_last_white_slice(third_ventricle) or (128 + 35)

        rois = []
        for hemis, thresh in zip(hemisphere, threshold):
            for i in range(first_slice + 1, last_slice + 1):
                coronal_slice = src[:, :, i]
                result_choroid = np.zeros_like(src)

                modelpath = os.path.join(
                    model_base_path,
                    f"choroidal_fissure_{hemis.lower()}",
                    "unet_train.pth",
                )
                # TODO: Adicionar aqui um validador se o caminho do modelo existe
                model = load_model(modelpath=modelpath)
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
