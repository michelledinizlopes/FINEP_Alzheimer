import cv2
import mahotas
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage.filters import maximum_filter, minimum_filter
from skimage import measure
from skimage.color import label2rgb
from skimage.feature import peak_local_max
from skimage.morphology import flood_fill
from skimage.segmentation import watershed
from skimage.util import img_as_ubyte

# from pardini_mask_methods import *
from finep_alzheimer.utils.deprecated.pardini_mask_methods import (
    pre_processing_1,
)


def plot_comparition(
    img1: np.ndarray,
    img2: np.ndarray,
    title1: str = "Imagem 1",
    title2: str = "Imagem 2",
    figsize: tuple[int, int] = (8, 5),
    cmap: str = "gray",
):
    # if not img1 or not img2:
    #     raise TypeError("The source images can not be None type")
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=figsize)
    ax[0].imshow(img1, cmap=cmap)
    ax[0].set_title(title1)
    ax[1].imshow(img2, cmap=cmap)
    ax[1].set_title(title2)
    plt.show()


def load_and_normalize_image_axial(
    src: str,
    slice: int,
    axis: str = "z",
    use_mid_slice: bool = False,
    plot_img: bool = False,
):
    if axis not in ["x", "y", "z"]:
        raise ValueError("The axis must be one of x, y or z")

    raw_img = nib.load(src).get_fdata()
    target_slice = slice

    if use_mid_slice:
        if axis == "x":
            mid_slice = raw_img.shape[0] // 2
            target_slice += mid_slice
            slice_img = raw_img[target_slice, :, :]
        elif axis == "y":
            mid_slice = raw_img.shape[1] // 2
            target_slice += mid_slice
            slice_img = raw_img[:, target_slice, :]
        else:
            mid_slice = raw_img.shape[2] // 2
            target_slice += mid_slice
            slice_img = raw_img[:, :, target_slice]

    img = cv2.normalize(
        slice_img,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_32F,
    )
    img = img.astype(np.uint8)

    if plot_img:
        plt.imshow(img.T, cmap="gray")
        plt.show()

    return img.T


def clahe_intensity_correction(
    img: np.ndarray,
    clipLimit: float = 2.0,
    tileGridSize: tuple[int, int] = (8, 8),
    plot_img: bool = False,
):
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    clahe = clahe.apply(img)

    if plot_img:
        plot_comparition(img, clahe, title1="Original", title2="Clahe")

    return clahe


def method_threshold(
    corrected_img: np.ndarray,
    normalized_img: np.ndarray,
    method: str = "otsu",
    plot_img: bool = False,
):
    """Riddler-Calvard"""
    if method.lower() not in ["otsu", "river"]:
        raise ValueError("Wrong method, try one of ['otsu', 'rc']")

    blur = cv2.GaussianBlur(src=corrected_img, ksize=(3, 3), sigmaX=0)
    if method.lower() == "otsu":
        mtd = mahotas.thresholding.otsu(blur)
    else:
        mtd = mahotas.thresholding.rc(blur)

    t = normalized_img.copy()
    t[t > mtd] = 255
    t[t < mtd] = 0

    if plot_img:
        plot_comparition(
            corrected_img,
            t,
            title1="Original",
            title2=f"Método {method.upper()}",
        )

    return t


def skull_strip(src: np.ndarray, plot_img: bool = False):
    ret, markers = cv2.connectedComponents(src)
    # Get the area taken by each component. Ignore label 0 since
    # this is the background
    marker_area = [
        np.sum(markers == m) for m in range(np.max(markers)) if m != 0
    ]
    # Get label of largest component by area
    larges_component = np.argmax(marker_area) + 1
    # Get pixels wich correspond to the brain
    brain_mask = markers == larges_component
    # Convert brain_mask to an image matrix
    brain_mask = np.uint8(brain_mask)

    if plot_img:
        plot_comparition(
            src,
            brain_mask,
            title1="Threshold",
            title2="Skull Strip",
        )

    return brain_mask


def brain_mask(src: np.ndarray, plot_img: bool = False):
    # find contours
    mask = np.zeros_like(src)
    # contours, hierarchy = cv2.findContours(canny, cv2.RETR_EXTERNAL,
    # cv2.CHAIN_APPROX_SIMPLE)
    contours = cv2.findContours(
        src, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[-2]
    # find contours withou approx
    cnt = sorted(contours, key=cv2.contourArea)[-1]
    # get the length of the contour
    arclen = cv2.arcLength(cnt, True)
    # do approx
    eps = 0.0005
    epsilon = arclen * eps
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    print("contours: ", len(contours))
    print("largest contour has ", len(contours[0]), "points")

    cv2.drawContours(mask, [approx], -1, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.fillPoly(mask, pts=[approx], color=(255, 255, 255))

    if plot_img:
        plot_comparition(
            src,
            mask,
            title1="Skull Stripped",
            title2="Brain Mask",
        )

    return mask


def brain_mask_correction(
    src: np.ndarray, apply_blur: bool = True, plot_img: bool = False
):
    # Aplique uma operação de fechamento para preencher
    # pequenos buracos na máscara
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask_closed = cv2.morphologyEx(src, cv2.MORPH_CLOSE, kernel)
    # Aplique uma operação de abertura para remover
    # pequenas saliências na máscara
    mask_smooth = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel)
    # Encontre os contornos na máscara suavizada
    cont, _ = cv2.findContours(
        mask_smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # Crie uma imagem preta do mesmo tamanho da máscara
    filled_mask = np.zeros_like(src)
    # Desenhe os contornos na imagem preta com o valor 255
    cv2.drawContours(
        filled_mask, cont, -1, (255, 255, 255), thickness=cv2.FILLED
    )
    # Combine a máscara original com a máscara preenchida nos sulcos
    final_mask = cv2.bitwise_or(src, filled_mask)

    if apply_blur:
        final_mask = cv2.GaussianBlur(final_mask, (3, 3), 0)

    if plot_img:
        plot_comparition(
            src,
            final_mask,
            title1="First Mask",
            title2="Final Mask",
        )

    return final_mask


"""if __name__ == "__main__":
    # carrega a imagem e realiza normalização
    norm = load_and_normalize_image_axial(
        src="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/N4_bias_correct/sub-OAS30035_N4_bias_corrected.nii.gz",
        slice=16,
        axis="y",
        use_mid_slice=True,
        plot_img=False,
    )

    cntr = pre_processing_1(stack=norm, method="0")
    # cntr = method_0(norm)
    # cntr = method_harealength(norm)
    # cntr = method_watershed(norm)
    # cntr = method_watershed(norm)

    plot_comparition(norm, cntr[0, :, :], "Original", "Mask")

    masked = cv2.bitwise_and(src1=norm, src2=norm, mask=cntr[0, :, :])

    plot_comparition(norm, masked, "Original", "Masked")"""


if __name__ == "__main__":
    # carrega a imagem e realiza normalização
    norm = load_and_normalize_image_axial(
        src="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/N4_bias_correct/sub-OAS30035_N4_bias_corrected.nii.gz",
        slice=16,
        axis="x",
        use_mid_slice=True,
        plot_img=False,
    )

    # aplicar equalização de histograma CLAHE
    img = clahe_intensity_correction(
        img=norm, plot_img=False, clipLimit=2, tileGridSize=(2, 2)
    )

    # aplicação de threshold na imagem para destaque de região
    # de interesse
    img = method_threshold(
        corrected_img=norm, normalized_img=img, method="otsu", plot_img=False
    )

    # correção através morfologia matemática Erosion e Dilation
    kernel = np.ones((5, 5), np.uint8)

    # dilation = cv2.dilate(src=img, kernel=kernel, iterations=1)
    # plot_comparition(img, dilation, "Default", "Dilation")

    # erosion = cv2.erode(src=dilation, kernel=kernel, iterations=1)
    # plot_comparition(img, erosion, "Default", "Erosion")

    # closing = cv2.morphologyEx(src=img, op=cv2.MORPH_CLOSE, kernel=kernel)
    # plot_comparition(img, erosion, "Default", "Dilation - erosion")

    # remoção do crânio
    img = skull_strip(src=img, plot_img=False)

    # geração da primeira fase da máscara
    img = brain_mask(src=img, plot_img=False)

    # correção da máscara gerada
    img = brain_mask_correction(src=img, apply_blur=True, plot_img=False)

    # aplicação da máscara na imagem real
    img = cv2.bitwise_and(src1=norm, src2=norm, mask=img)
    # plt.imshow(img, cmap="gray")
    # plt.show()

    # plt.hist(img.flatten(), bins=256, range=(1, 255))
    # plt.show()

    print(img.shape)

    from copy import deepcopy

    from sklearn.mixture import GaussianMixture as GMM

    img2 = deepcopy(img)

    img2 = img2.reshape((-1, 1))

    """
    gmm_model = GMM(n_components=3, covariance_type="tied").fit(img2)

    gmm_labels = gmm_model.predict(img2)

    original_shape = img.shape

    segmented = gmm_labels.reshape(original_shape[0], original_shape[1])

    print(gmm_labels.shape)
    plt.imshow(segmented, cmap="gray")
    plot_comparition(img, segmented, "Masked", "Segmented")
    # plt.hist(gmm_labels, bins=100, range=(0, 2))
    plt.show()
    """
    from scipy.stats import norm

    g = GMM(n_components=3, covariance_type="tied")
    g.fit(img2)
    weights = g.weights_
    means = g.means_
    covars = g.covariances_

    x_axis = img.flatten()
    x_axis.sort()

    plt.hist(
        img.flatten(),
        bins=100,
        histtype="bar",
        density=True,
        ec="red",
        alpha=0.5,
        range=(1, 255),
    )
    # plt.plot(
    #     x_axis,
    #     weights[0] * norm.pdf(x_axis, means[0], np.sqrt(covars[0])).ravel(),
    #     c="red",
    # )
    # plt.plot(
    #     x_axis,
    #     weights[1] * norm.pdf(x_axis, means[1], np.sqrt(covars[1])).ravel(),
    #     c="green",
    # )
    # plt.plot(
    #     x_axis,
    #     weights[2] * norm.pdf(x_axis, means[2], np.sqrt(covars[2])).ravel(),
    #     c="blue",
    # )

    # plt.grid()
    # plt.show()
    # print(means)

    T, b1 = cv2.threshold(img, 45, 255, cv2.THRESH_BINARY)
    T2, b2 = cv2.threshold(img, 109, 255, cv2.THRESH_BINARY)

    # b2 = np.invert(b2)

    final = cv2.bitwise_and(src1=b1, src2=b1, mask=b2)
    kernel = np.ones((3, 3), np.uint8)
    # final = cv2.erode(src=final, kernel=kernel, iterations=1)
    final = cv2.dilate(src=final, kernel=kernel, iterations=1)

    final = np.invert(final)

    final = cv2.bitwise_and(src1=b1, src2=b1, mask=final)
    # final = cv2.inRange(img, 45, 109)

    plt.imshow(final, cmap="gray")
    plt.show()
