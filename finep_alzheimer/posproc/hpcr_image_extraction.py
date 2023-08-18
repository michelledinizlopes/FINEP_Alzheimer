from copy import deepcopy

import numpy as np


def hpcr_image_extractor(src: np.ndarray, masks: list) -> np.ndarray:
    orig = deepcopy(src)
    for i, _mask in enumerate(masks):
        mask = _mask.data
        isolated = orig * mask
        masks[i].structure, masks[i].data = "hpcr_image", isolated

    return masks
