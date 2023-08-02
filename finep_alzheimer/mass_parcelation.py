import math
from copy import deepcopy

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.stats import norm
from skimage.measure import marching_cubes
from sklearn.mixture import GaussianMixture as GMM

from finep_alzheimer.utils.nifti import save
from finep_alzheimer.utils.utils import apply_mask

img = nib.load(
    "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30007/fs_d0061/mri/parahippocampal_left.nii.gz"
)
affine = img.affine
img = img.get_fdata()
mask = nib.load(
    "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30007/fs_d0061/mri/mask.mgz"
).get_fdata()


def cut_roi_from_segmented_file(src: np.ndarray) -> np.ndarray:
    verts, faces, normals, values = marching_cubes(
        volume=src, level=0, spacing=(1, 1, 1)
    )

    scale_min = np.min(verts, axis=0)
    scale_max = np.max(verts, axis=0)

    roi = src[
        int(scale_min[0]) : int(scale_max[0]),
        int(scale_min[1]) : int(scale_max[1]),
        int(scale_min[2]) : int(scale_max[2]),
    ]
    print(roi.shape)
    return roi


def clahe_threshold(src: np.ndarray) -> np.ndarray:
    img = np.uint8(src)

    img = cv2.GaussianBlur(src=img, ksize=(1, 1), sigmaX=1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    clahe_slices = [clahe.apply(slice_2d) for slice_2d in img]

    # stack = np.stack(clahe_slices, axis=0)
    stack = np.stack(img, axis=0)

    return stack


def calc_gaussian_intersection(means, weights, covars, x_axis):
    max_mean_id = np.where(means == np.amax(means))[0]
    min_mean_id = np.where(means == np.amin(means))[0]
    median_mean_id = [
        i for i in (0, 1, 2) if i not in (max_mean_id, min_mean_id)
    ]

    print(
        f"\nabaixo: {min_mean_id}\nacima: {max_mean_id}\nmeio: {median_mean_id}"
    )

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

    print(f"Intersection: {[inters1, inters2]}")

    return inters1, inters2


if __name__ == "__main__":
    res = apply_mask(src=img, mask=mask)

    cut = cut_roi_from_segmented_file(res)

    img = deepcopy(cut)
    # img =
    clahe = clahe_threshold(img)

    img = clahe

    zero_mask = img != 0
    clean_img = img[zero_mask]

    g = GMM(n_components=3, covariance_type="tied", tol=0.001)
    g.fit(clean_img.reshape(-1, 1))
    weights = g.weights_
    means = g.means_
    covars = g.covariances_

    x_axis = img.flatten()
    x_axis.sort()

    plt.hist(
        img.flatten(),
        bins=256,
        histtype="bar",
        density=True,
        ec="red",
        alpha=0.5,
        range=(1, 255),
    )

    colors = ["red", "green", "blue", "pink", "purple"]

    for i, color in enumerate(colors[: len(means)]):
        plt.plot(
            x_axis,
            weights[i]
            * norm.pdf(x_axis, means[i], np.sqrt(covars[0])).ravel(),
            c=color,
        )

    print(
        "Means: ",
        means,
        "\n",
        "Covariances: ",
        covars,
        "\n",
        "Weights: ",
        weights,
    )

    plt.grid()

    # Aqui fazer essa distinção para posteriormente corrigir os valores abaixo para intersecção
    inter1, inter2 = calc_gaussian_intersection(
        means=means, weights=weights, covars=covars, x_axis=x_axis
    )

    # binary_mask = img <= math.floor(means.max())
    # binary_mask = img > interseccao_valor
    binary_mask = img >= inter1
    binary_mask_top = img <= inter2 - 10
    b_mask = binary_mask * binary_mask_top
    # thresholded_image = img * binary_mask
    thresholded_image = img * b_mask

    volume = np.sum(thresholded_image != 0) * np.prod((1, 1, 1))

    print(f"Gray Matter volume: {volume}")

    # nifti = nib.Nifti1Image(dataobj=thresholded_image, affine=affine)
    # nifti = nib.Nifti1Image(dataobj=img, affine=affine)

    # nib.save(
    #     img=nifti,
    #     filename="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30007/fs_d0061/mri/full.nii.gz",
    # )

    # plt.show()
