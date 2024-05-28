import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from skimage import measure

from finep_alzheimer.utils.nifti import (
    find_first_white_slice,
    find_last_white_slice,
)


def choroid_metrics(src: np.ndarray, threshold: int = 20) -> dict:
    first_slice = find_first_white_slice(data=src)
    last_slice = find_last_white_slice(data=src)

    output = {}

    for slc in range(first_slice, last_slice + 1):
        slice_coronal = src[:, :, slc]
        if np.sum(slice_coronal) < threshold:
            continue
        # Assuming your src is binary (zeros and ones)
        labeled_mask, num_labels = measure.label(
            slice_coronal, connectivity=2, return_num=True
        )
        # labeled_mask, num_labels = measure.label(slice_coronal, connectivity=2, return_num=True)

        # Calculate region properties
        props = measure.regionprops_table(
            labeled_mask,
            properties=(
                "centroid",
                "orientation",
                "axis_major_length",
                "axis_minor_length",
                "area",
            ),
        )
        df = pd.DataFrame(props)

        output[f"slice_coronal_{slc}"] = df.to_dict("records")

    return output


if __name__ == "__main__":
    mask_image = nib.load(
        "/home/andre/gitworkspace/ENACOM/FINEP/ALZHEIMER/FINEP-Alzheimer/notebooks/data/teste_dsmri_3/sub-OAS30007/fs_d3807/rois/choroid-fissure_left.nii.gz"
    ).get_fdata()

    output = choroid_metrics(src=mask_image)

    import json

    with open("/home/andre/Imagens/file.json", "w") as f:
        json.dump(output, f, indent=2)
