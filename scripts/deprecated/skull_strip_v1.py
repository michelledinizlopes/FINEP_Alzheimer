import math
from typing import Callable, Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.restoration import denoise_tv_chambolle
from sklearn.mixture import GaussianMixture

from finep_alzheimer.preproc.denoise import denoise_method as denoise_mtd_func
from finep_alzheimer.utils.deprecated.skull_strip_axial import (
    brain_mask,
    brain_mask_correction,
    clahe_intensity_correction,
    load_and_normalize_image_axial,
    method_threshold,
    skull_strip,
)
from finep_alzheimer.utils.utils import get_subject


class SkullStrip:
    denoise: Callable = None
    plot_thresh = False

    def __init__(
        self,
        src: str,
        slice: int,
        axis: Literal["x", "y", "z"] = "x",
        denoise_method: Literal["tv", "bilateral", "wavelet"] = "tv",
        use_mid_slice: bool = False,
    ):
        self.src = src
        self.slice = slice
        self.axis = axis
        self.use_mid_slice = use_mid_slice
        self.denoise_method = denoise_method

    @staticmethod
    def rotate(img):
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center=center, angle=180, scale=1.0)
        rot = cv2.warpAffine(src=img, M=M, dsize=(w, h))
        return rot

    def background_strip(self, img):
        res = clahe_intensity_correction(
            img=img, plot_img=False, clipLimit=2, tileGridSize=(2, 2)
        )
        # aplicação de threshold na imagem para destaque de região
        # de interesse
        res = method_threshold(
            corrected_img=img,
            normalized_img=res,
            method="otsu",
            plot_img=False,
        )
        # remoção do crânio
        res = skull_strip(src=res, plot_img=False)
        # geração da primeira fase da máscara
        res = brain_mask(src=res, plot_img=False)
        # correção da máscara gerada
        res = brain_mask_correction(src=res, apply_blur=True, plot_img=False)
        # aplicação da máscara na imagem real
        res = cv2.bitwise_and(src1=img, src2=img, mask=res)

        return res

    def denoise(self, img):
        tv = denoise_tv_chambolle(image=img, weight=0.06)
        res = tv.copy()
        res = cv2.normalize(
            tv,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
            dtype=cv2.CV_32F,
        )
        res = res.astype(np.uint8)

        return res

    def GMM(self, img):
        mask_zero_filter = img != 0

        clean_img = img[mask_zero_filter]

        img2 = clean_img.reshape((-1, 1))

        g = GaussianMixture(n_components=2, covariance_type="tied", tol=0.001)
        g.fit(img2)

        self.weights = g.weights_
        self.means = g.means_
        self.covars = g.covariances_

    def trheshold(self, img):
        _means = self.means.flatten()
        thresh_mean = math.ceil((_means[0] + _means[1]) / 2)
        T, b1 = cv2.threshold(img, thresh_mean, 255, cv2.THRESH_BINARY)

        if self.plot_thresh:
            plt.imshow(b1, cmap="gray")
            plt.axis("off")
            plt.title("Threshold")
            plt.show()
        return b1

    def mask_builder(self, img):
        ret, markers = cv2.connectedComponents(img, connectivity=8)
        # Get the area taken by each component. Ignore label 0 since
        # this is the background
        marker_area = [
            np.sum(markers == m) for m in range(np.max(markers)) if m != 0
        ]
        # Get label of largest component by area
        larges_component = np.argmax(marker_area) + 1
        # Get pixels wich correspond to the brain
        brain_mask = markers == larges_component

        brain_mask = np.uint8(brain_mask)

        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask_closed = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel2)

        # Aplique uma operação de abertura para remover pequenas
        # saliências na máscara
        mask_smooth = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel2)

        # Encontre os contornos na máscara suavizada
        cont, _ = cv2.findContours(
            mask_smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Crie uma imagem preta do mesmo tamanho da máscara
        filled_mask = np.zeros_like(brain_mask)

        # Desenhe os contornos na imagem preta com o valor 255
        cv2.drawContours(
            filled_mask, cont, -1, (255, 255, 255), thickness=cv2.FILLED
        )

        # Combine a máscara original com a máscara preenchida nos sulcos
        pre_mask = cv2.bitwise_or(brain_mask, filled_mask)

        final_mask = cv2.GaussianBlur(pre_mask, ksize=(5, 5), sigmaX=0)

        return final_mask

    def fit(self):
        self.norm_img = load_and_normalize_image_axial(
            src=self.src,
            slice=self.slice,
            axis=self.axis,
            use_mid_slice=self.use_mid_slice,
            plot_img=False,
        )

        self.norm_rot_img = self.rotate(self.norm_img)

        self.bg_stripped = self.background_strip(self.norm_rot_img)

        if self.denoise:
            self.denoised_img = self.denoise(self.bg_stripped)
        else:
            self.denoised_img = denoise_mtd_func(
                src=self.bg_stripped, method=self.denoise_method
            )

        self.GMM(self.denoised_img)

        self.thresh = self.trheshold(self.denoised_img)

        self.mask = self.mask_builder(self.thresh)

    def predict(self, plot: bool = False):
        res = cv2.bitwise_and(
            src1=self.norm_rot_img, src2=self.norm_rot_img, mask=self.mask
        )

        if plot:
            fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(13, 5))

            ax[0].imshow(self.norm_rot_img, cmap="gray")
            ax[0].set_title("Default")
            ax[0].axis("off")

            ax[1].imshow(self.mask, cmap="gray")
            ax[1].set_title("Mask")
            ax[1].axis("off")

            ax[2].imshow(res, cmap="gray")
            ax[2].set_title("Masked MRI")
            ax[2].axis("off")

            plt.show()

        return res


if __name__ == "__main__":
    stp = SkullStrip(
        src=get_subject(sub="30939"),
        slice=16,
        axis="x",
        denoise_method="tv",
        use_mid_slice=True,
    )
    stp.plot_thresh = True
    stp.fit()

    img = stp.predict(plot=True)
