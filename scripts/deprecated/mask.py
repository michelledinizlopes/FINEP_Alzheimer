import cv2

from finep_alzheimer.utils.deprecated.pardini_mask_methods import (
    pre_processing_1,
)
from finep_alzheimer.utils.deprecated.skull_strip_axial import (
    load_and_normalize_image_axial,
    plot_comparition,
)

if __name__ == "__main__":
    # carrega a imagem e realiza normalização
    norm = load_and_normalize_image_axial(
        src="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/N4_bias_correct/sub-OAS30035_N4_bias_corrected.nii.gz",
        slice=16,
        axis="z",
        use_mid_slice=True,
        plot_img=False,
    )

    cntr = pre_processing_1(stack=norm, method="harealength")
    # "0", "watershed", "harealength", "histcomp", "histcomp_halc"

    plot_comparition(norm, cntr[0, :, :], "Original", "Mask")

    masked = cv2.bitwise_and(src1=norm, src2=norm, mask=cntr[0, :, :])

    plot_comparition(norm, masked, "Original", "Masked")
