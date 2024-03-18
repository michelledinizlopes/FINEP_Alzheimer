from typing import Literal

import nibabel as nib
import numpy as np
from skimage.measure import centroid

from finep_alzheimer.utils.labels import label_lookups

LABELS = {
    "labels": [
        # "Inf-Lat-Vent",
        "Cerebellum-White-Matter",
        "Thalamus-Proper",
        "Brain-Stem",
        "Hippocampus",
        "VentralDC",
        "parahippocampal",
        "entorhinal",
    ],
    "right": {
        "white_matter": 41,
        "cerebellum_tent": 6,
        "3rd-Ventricle": 14,
    },
    "left": {
        "white_matter": 2,
        "cerebellum_tent": 2,
        "3rd-Ventricle": 14,
    },
}


def find_last_white_slice(img):
    for i in range(img.shape[2] - 1, -1, -1):
        # Extract the slice
        slice_data = img[:, :, i]

        # Check if the slice has any value greater than 1
        if np.any(slice_data > 0):
            return i  # Returning the index of the last slice with a value greater than 1
    return None  # Return None if no slice with a value greater than 1 is found


def find_first_white_slice(img):
    for i in range(img.shape[2]):
        # Extract the slice
        slice_data = img[:, :, i]

        # Check if the slice has any white region (assuming white as value 1)
        if np.any(slice_data > 0):
            return (
                i  # Returning the index of the first slice with a white region
            )
    return None  # Return None if no slice with a white region is found


def get_lower_point(data: np.ndarray, slice: int) -> tuple:
    data = data[:, :, slice]
    data_white = np.argwhere(data > 0)
    x, y = np.split(data_white, 2, 1)
    x_min, y_max = np.min(x), np.max(y)
    lower_point = x_min, y_max, slice
    return lower_point


def get_higher_point(data: np.ndarray, slice: int) -> tuple:
    data = data[:, :, slice]
    data_white = np.argwhere(data > 0)
    x, y = np.split(data_white, 2, 1)
    x_max, y_min = np.max(x), np.min(y)
    higher_point = x_max, y_min, slice
    return higher_point


def segment_roi(
    src: np.ndarray,
    structure: str,
    hemisphere: Literal["right", "left"],
) -> np.ndarray:
    """
    Segments a region of interest (ROI) from the source image.

    Parameters
    ----------
    src : np.ndarray
        The source image.
    structure : str
        The name of the segmented structure.
    hemisphere : Literal["left", "right", "both"]
        The hemisphere of the segmented structure.

    Returns
    -------
    np.ndarray
        A tuple containing the segmented ROI, vertices, faces, normals, values,
        volume, width, length, height, and surface area of the segmentedregion.
    """
    test_cond = np.in1d(src, structure).reshape(src.shape)
    roi = np.where(test_cond, 1, 0)

    return roi


def extract_rois_around(
    DKT_atlas: np.ndarray,
    noCCseg_atlas: np.ndarray,
    cerebellum_tent_atlas: np.ndarray,
    hemisphere: Literal["right", "left"],
):
    if not isinstance(DKT_atlas, np.ndarray) or not isinstance(
        noCCseg_atlas, np.ndarray
    ):
        raise ValueError(
            "DKT_atlas and noCCseg_atlas must be of type numpy.ndarray"
        )

    mask = np.zeros_like(DKT_atlas)

    for lb in LABELS["labels"]:
        try:
            label = label_lookups(lb, hemisphere)
            roi = segment_roi(
                src=DKT_atlas, structure=label, hemisphere=hemisphere
            )
            mask += roi
        except Exception as e:
            print(e)

    try:
        label = LABELS.get(hemisphere).get("white_matter")
        roi = segment_roi(
            src=noCCseg_atlas, structure=label, hemisphere=hemisphere
        )
    except Exception as e:
        print(e)
    else:
        mask += roi

    try:
        label = LABELS.get(hemisphere).get("cerebellum_tent")
        roi = segment_roi(
            src=cerebellum_tent_atlas, structure=label, hemisphere=hemisphere
        )

        initial_slice = find_first_white_slice(roi)
        final_slice = find_last_white_slice(roi)
        print(initial_slice, final_slice)

        mask[:, :, :initial_slice] = 0
        mask[:, :, final_slice:] = 0

        for slice in range(initial_slice, final_slice + 1):
            higher = get_higher_point(roi, slice)
            for i in range(10):
                x, y, z = higher
                if hemisphere == "right":
                    roi[x, y - 1, z] = 1
                    roi[x + 1, y - 1, z] = 1
                    higher = (x + 1, y - 1, z)
                else:
                    roi[x, y - 1, z] = 1
                    roi[x - 1, y - 1, z] = 1
                    higher = (x - 1, y - 1, z)
    except Exception as e:
        print(e)
    else:
        mask += roi

    try:
        label = label_lookups("Hippocampus", hemisphere)
        hippocampus_points = segment_roi(
            src=DKT_atlas, structure=label, hemisphere=hemisphere
        )

        label = LABELS.get(hemisphere).get("3rd-Ventricle")
        third_ventricle_points = segment_roi(
            src=DKT_atlas, structure=label, hemisphere=hemisphere
        )

        if hippocampus_points.size > 0:
            min_x_coordinates = np.where(hippocampus_points == 1)[0]
            mask[: min_x_coordinates[0], :, :] = 0

        if third_ventricle_points.size > 0:
            centroid_2 = centroid(third_ventricle_points)
            centroid_3 = (int(centroid_2[0]), int(centroid_2[1]))

            # Apply the transformation to the image
            mask[:, : centroid_3[1], :] = 0
    except Exception as e:
        print(e)

    return mask


if __name__ == "__main__":
    # raw_img = nib.load(
    #     "/home/andre/Downloads/sub-OAS30007/fs_d0061/mri/aparc.DKTatlas+aseg.deep.mgz"
    # )
    raw_img = nib.load(
        "/home/andre/Downloads/OAS30237/fs_d2478/mri/aparc.DKTatlas+aseg.deep.mgz"
    )
    data_img = raw_img.get_fdata()

    # raw_white = nib.load(
    #     "/home/andre/Downloads/sub-OAS30007/fs_d0061/mri/aseg.auto_noCCseg.mgz"
    # )
    raw_white = nib.load(
        "/home/andre/Downloads/OAS30237/fs_d2478/mri/aseg.auto_noCCseg.mgz"
    )
    white_img = raw_white.get_fdata()

    raw_tent = nib.load(
        "/home/andre/Downloads/OAS30237/fs_d2478/STC_30237-d2478.nii.gz"
    ).get_fdata()

    mask = extract_rois_around(
        DKT_atlas=data_img,
        noCCseg_atlas=white_img,
        cerebellum_tent_atlas=raw_tent,
        hemisphere="right",
    )
    mask[mask > 0] = 1

    save_img3 = nib.Nifti1Image(dataobj=mask, affine=raw_img.affine)
    nib.save(img=save_img3, filename="mask_30237-d2478.nii.gz")


# import cv2
# import matplotlib.pyplot as plt

# # cut in the right
# import nibabel as nib
# import numpy as np
# from skimage.measure import centroid, find_contours

# hippocampus_data = nib.load(
#     "/home/enacom/Downloads/Testes_atlas_fs/53.0.nii.gz"
# ).get_fdata()
# image_data = nib.load(
#     "/home/enacom/Downloads/james_mask_right_complet.nii.gz"
# ).get_fdata()
# third_ventricle_data = nib.load(
#     "/home/enacom/Downloads/Testes_atlas_fs/14.0.nii.gz"
# ).get_fdata()


# for slice_idx in range(114, 128):
#     # hippocampus_slice = hippocampus_data[:, :, slice_idx]
#     # hippocampus_points = np.argwhere(hippocampus_slice > 0)

#     if hippocampus_points.size > 0:
#         min_x_hippo = np.min(hippocampus_points[:, 0])
#         max_y_hippo = np.max(hippocampus_points[:, 1])

#         image_data[:min_x_hippo, :, slice_idx] = 0

#     third_ventricle_slice = third_ventricle_data[:, :, slice_idx]
#     third_ventricle_points = np.argwhere(third_ventricle_slice > 0)

#     if third_ventricle_points.size > 0:
#         centroid_2 = centroid(third_ventricle_data[:, :, slice_idx])
#         centroid_3 = (int(centroid_2[0]), int(centroid_2[1]))

#         # Apply the transformation to the image
#         image_data[: centroid_3[0], : centroid_3[1], slice_idx] = 0
