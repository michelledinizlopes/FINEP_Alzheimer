import cv2
import matplotlib.pyplot as plt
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


def find_countours_custom(img):
    """

    Args:
        img (array_like): uint8 image to find contours

    Returns:
        list: points representing the contours found

    """
    cntrs, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cntrs = sorted(cntrs, key=cv2.contourArea, reverse=True)[:10]
    return cntrs


def method_0(stack):
    """

    Method to find a segmentation mask for the brain using OpenCV Find Contours evaluating which contour to keep using
    the area of each contours

    Args:
        stack (array_like): all slices of a DICOM stacked in order

    Returns:
        array_like: segmentation mask of all input slices

    """
    # stack = np.clip(stack, 0, 100).astype(np.uint8)
    # stack = stack.astype(np.uint8)
    image_t = stack.copy()
    x_mask = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # for i in range(0, len(stack), 1):
    median_img = image_t.copy()
    bg = cv2.erode(median_img, kernel, iterations=1)
    bg = cv2.morphologyEx(bg, cv2.MORPH_CLOSE, kernel1, iterations=1)
    bg = cv2.morphologyEx(bg, cv2.MORPH_OPEN, kernel1, iterations=1)

    cntrs = find_countours_custom(bg)
    contours_brain = []
    for cx in range(len(cntrs)):
        c = cntrs[cx]
        area = cv2.contourArea(c)
        if 15000 <= area <= 240000:
            contours_brain.append(c)

    img_mask = np.zeros(stack.shape[:], np.uint8) * 255
    img_mask = cv2.drawContours(img_mask, contours_brain, -1, 255, -1)
    img_mask1 = cv2.erode(img_mask, kernel, iterations=1)

    x_mask.append(img_mask1)
    return np.array(x_mask, dtype=np.uint8)


class DictTree(dict):
    """

    Simple tree-like class as a python dictionary

    """

    def __missing__(self, key):
        value = self[key] = type(self)()
        return value


def method_harealength(stack):
    """
    Method to find a segmentation mask for the brain using OpenCV Find Contours evaluating which contour to keep using
    the area of each contours, the length and the hierarchy of the contours

    Args:
        stack (array_like): all slices of a DICOM stacked in order

    Returns:
        array_like: segmentation mask of all input slices

    """
    # stack = np.clip(stack, 0, 100).astype(np.uint8)
    # stack = stack.astype(np.uint8)
    image_t = stack.copy()
    x_mask = []
    # for i in range(0, len(stack), 1):
    # image = image_t[i]
    image = image_t.copy()

    # GET BINARY IMAGE
    binary_image = (minimum_filter(image, size=(5, 5)) > 0).astype("uint8")

    # FIND CONTOURS
    contours = cv2.findContours(
        binary_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    contours_points = [cntr for cntr in contours[0]]
    contour_info = (
        [
            (idx, hierarchy)
            for idx, hierarchy in enumerate(contours[1].tolist()[0])
        ]
        if len(contours_points) >= 1
        else None
    )
    contour_df = pd.DataFrame(data=contour_info, columns=["idx", "hierarchy"])

    # GET CONTOUR AREA AND LENGTH INFO
    contour_df["area"] = [
        cv2.contourArea(contour) for contour in contours_points
    ]
    contour_df["length"] = [
        cv2.arcLength(contour, True) for contour in contours_points
    ]

    # FILTER CONTOURS BY AREA
    contour_df = contour_df[contour_df["area"] >= 5000]
    if contour_df.shape[0] > 3:
        contour_df = contour_df[
            contour_df["area"] >= contour_df["area"].mean()
        ]
    contour_df = contour_df.sort_values(
        axis=0, by="area", ascending=False
    ).iloc[:3]

    # FILTER CONTOURS USING HIERARCHY
    hierarchy = DictTree()
    for _, row in contour_df.iterrows():
        hierarchy[row["hierarchy"][3]][row["idx"]] = 0

    node_type = list()
    for row in contour_df.iterrows():
        node_type.append(0 if any(list(hierarchy[row[0]].keys())) else 1)

    contour_df["type"] = node_type

    contour_leaf = contour_df[contour_df["type"] == 1]

    # FIND BEST CONTOUR
    if contour_leaf.shape[0] >= 1:
        best_idx = contour_leaf.sort_values(by="area", ascending=False).iloc[
            0
        ]["idx"]
        best_contour = contours_points[best_idx]

        kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        mask = np.zeros(image.shape, np.uint8)
        mask = cv2.drawContours(mask, [best_contour], 0, 255, -1)
        filled_mask = cv2.erode(
            maximum_filter(mask, size=(8, 8)), kernel1, iterations=1
        )
    else:
        filled_mask = np.zeros(image.shape, np.uint8)

    x_mask.append(filled_mask)

    return np.array(x_mask, dtype=np.uint8)


def scale_array(arr):
    """

    Scale array from [min, max] to [0, 1]

    Args:
        arr (array_like): input array to scale

    Returns:
        array_like: scaled array

    """
    maxv, minv = np.max(arr), np.min(arr)
    if (maxv - minv) == 0:
        ret = arr - minv
    else:
        ret = (arr - minv) / (maxv - minv)
    return (ret * 255).astype("uint8")


def method_watershed(stack):
    """

    Method to find a segmentation mask for the brain using OpenCV Find Contours on the segmented image returned from
    watershed algorithm evaluating which contour to keep using the area of each contours, the length and the hierarchy
    of the contours

    Args:
        stack (array_like): all slices of a DICOM stacked in order

    Returns:
        array_like: segmentation mask of all input slices

    """
    # stack = np.clip(stack, 0, 100).astype(np.uint8)
    image_t = stack.copy()
    x_mask = []
    # for i in range(0, len(stack), 1):
    # image = image_t[i]
    image = image_t.copy()
    # GET BINARY IMAGE
    binary_image = (minimum_filter(image, size=(5, 5)) > 0).astype("uint8")
    flood_image = (flood_fill(binary_image, (0, 0), 10) < 10).astype("uint8")

    # WATERSHED PROCESSING
    distance = ndi.distance_transform_edt(flood_image)
    local_maxi = peak_local_max(distance, min_distance=50, labels=flood_image)
    markers = ndi.label(local_maxi, structure=np.ones((3, 3)))[0]
    labels = watershed(
        -1 * distance, markers, mask=flood_image, watershed_line=True
    )

    # COMPLIMENTARY MASK
    inv_mask = maximum_filter((labels == 0).astype("uint8"), size=(3, 3))

    # GET CONTOURS USING AREA AND LENGTH
    contours = cv2.findContours(inv_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contours_points = [cntr for cntr in contours[0]]
    contour_info = [
        (idx, hierarchy)
        for idx, hierarchy in enumerate(contours[1].tolist()[0])
    ]
    contour_df = pd.DataFrame(data=contour_info, columns=["idx", "hierarchy"])

    contour_df["area"] = [
        cv2.contourArea(contour) for contour in contours_points
    ]
    contour_df["length"] = [
        cv2.arcLength(contour, True) for contour in contours_points
    ]

    # FILTER CONTOURS
    contour_df = contour_df[contour_df["area"] > 0]
    contour_df = contour_df[contour_df["area"] >= 5000]
    if contour_df.shape[0] > 3:
        contour_df = contour_df[
            contour_df["area"] >= contour_df["area"].mean()
        ]
    contour_df = contour_df.sort_values(
        axis=0, by="area", ascending=False
    ).iloc[:3]

    # FILTER CONTOURS USING HIERARCHY
    hierarchy = DictTree()
    for _, row in contour_df.iterrows():
        hierarchy[row["hierarchy"][3]][row["idx"]] = 0

    node_type = list()
    for row in contour_df.iterrows():
        node_type.append(0 if any(list(hierarchy[row[0]].keys())) else 1)

    contour_df["type"] = node_type

    #  KEEP LEAF NODES
    contour_leaf = contour_df[contour_df["type"] == 1]

    best_contour = [contours_points[i] for i in contour_leaf["idx"]]

    # DRAW CONTOURS
    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    mask = np.zeros(image.shape, np.uint8)
    mask = cv2.drawContours(mask, best_contour, -1, 255, -1)
    filled_mask = cv2.erode(
        maximum_filter(mask, size=(8, 8)), kernel1, iterations=1
    )

    x_mask.append(filled_mask)

    return np.array(x_mask, dtype=np.uint8)


def method_histcomp(stack):
    """

    Method to find a segmentation mask for the brain slice by first finding pixels of the complimentary region of the
    brain to delete the values outside the brain area and later use the OpenCV Find Contours function. The contours area
    is evaluated and used to determine which contours to keep.

    Args:
        stack (array_like): all slices of a DICOM stacked in order

    Returns:
        array_like: segmentation mask of all input slices

    """
    image_t = stack.copy()
    x_mask = []
    for i in range(0, len(stack), 1):
        image = image_t[i]
        image_scaled = scale_array(image)
        # GET BINARY IMAGE
        ctop = 5
        cbottom = image.min()
        comp = scale_array(np.clip(image, cbottom, ctop))
        comp[comp == 255] = 0

        comp = comp > 0
        comp = maximum_filter(comp, size=(7, 7)).astype("uint8")

        stg0 = ndi.morphology.binary_opening(comp)
        comp = stg0

        # REMOVE BRAIN COMPLEMENTARY REGION
        remove_comp = np.add(-1 * comp, (image_scaled > 0).astype("uint8"))

        remove_comp = (remove_comp > 0).astype("uint8")

        # BUILD AND SCALE NEW IMAGE ARRAY TO {0, 1}
        new_image = np.multiply(image_scaled, remove_comp)
        new_image = scale_array(new_image)

        # CONTOUR PROCESSING
        base = new_image.copy()

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        base = cv2.erode(base, kernel, iterations=3)

        cntrs, _ = cv2.findContours(
            base.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
        )

        contour_df = pd.DataFrame(data=None)

        # GET CONTOUR INFO
        contour_df["area"] = [cv2.contourArea(c) for c in cntrs]

        # FILTER CONTOURS
        contour_df = contour_df[contour_df["area"] > 2_500]
        contour_df = contour_df[contour_df["area"] < 130_000]

        cntrs = [cntrs[i] for i in contour_df.index]

        res = np.zeros(new_image.shape, "uint8")
        cv2.drawContours(res, cntrs, -1, 255, 1)

        filled_mask = ndi.morphology.binary_fill_holes(res)

        x_mask.append(filled_mask)

    return np.array(x_mask, dtype=np.uint8)


def method_histcomp_halc(stack):
    """

    Method to find a segmentation mask for the brain slice by first finding pixels of the complimentary region of the
    brain to delete the values outside the brain area and later use the OpenCV Find Contours function. The contours
    area, length, area-length ratio, convex hull area and original area ratio and contour hierarchy are evaluated and
    used to determine which contours to keep.

    Args:
        stack (array_like): all slices of a DICOM stacked in order

    Returns:
        array_like: segmentation mask of all input slices

    """
    image_t = stack.copy()
    x_mask = []
    for i in range(0, len(stack), 1):
        image = image_t[i].copy()
        image_scaled = scale_array(image.copy())
        # GET BINARY IMAGE
        ctop = 5
        cbottom = image.min()
        comp = scale_array(np.clip(image, cbottom, ctop))
        comp[comp == 255] = 0

        comp = comp > 0
        comp = maximum_filter(comp, size=(7, 7)).astype("uint8")

        stg0 = ndi.morphology.binary_opening(comp)
        comp = stg0

        # REMOVE BRAIN COMPLEMENTARY REGION
        remove_comp = np.add(-1 * comp, (image_scaled > 0).astype("uint8"))

        remove_comp = (remove_comp > 0).astype("uint8")

        # BUILD AND SCALE NEW IMAGE ARRAY TO {0, 1}
        new_image = np.multiply(image_scaled, remove_comp)
        new_image = scale_array(new_image)

        # CONTOUR PROCESSING
        base = new_image.copy()

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        base = cv2.erode(base, kernel, iterations=3)

        contours = cv2.findContours(base, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        contours_points = [cntr for cntr in contours[0]]
        if len(contours_points) >= 1:
            contour_info = [
                (idx, hierarchy)
                for idx, hierarchy in enumerate(contours[1].tolist()[0])
            ]
        else:
            contour_info = None
        contour_df = pd.DataFrame(
            data=contour_info, columns=["idx", "hierarchy"]
        )

        # GET CONTOUR INFO
        contour_df["area"] = [cv2.contourArea(c) for c in contours_points]
        contour_df["length"] = [
            cv2.arcLength(c, True) for c in contours_points
        ]
        contour_df["alratio"] = contour_df["area"] / contour_df["length"]
        contour_df["convex_area"] = [
            cv2.contourArea(cv2.convexHull(c)) for c in contours_points
        ]
        contour_df["convex_aaratio"] = (
            contour_df["convex_area"] / contour_df["area"]
        )

        contour_df = contour_df.fillna(0)

        # FILTER CONTOURS
        lim = (
            contour_df["alratio"].sort_values(ascending=False).tolist()[:3][-1]
            if contour_df.shape[0] > 0
            else 0
        )
        contour_df = contour_df[contour_df["alratio"] >= lim]

        contour_df = contour_df[contour_df["area"] > 2_500]
        contour_df = contour_df[contour_df["area"] < 130_000]

        contour_df = contour_df[
            contour_df["area"].max() / contour_df["area"] < 5
        ]
        contour_df = contour_df[
            contour_df["alratio"].max() / contour_df["alratio"] < 3
        ]

        # FILTER CONTOURS USING HIERARCHY
        hierarchy = DictTree()
        for _, row in contour_df.iterrows():
            hierarchy[row["hierarchy"][3]][row["idx"]] = 0

        node_type = list()
        for row in contour_df.iterrows():
            node_type.append(0 if any(list(hierarchy[row[0]].keys())) else 1)

        contour_df["type"] = node_type

        contour_df = contour_df[contour_df["type"] == 1]

        cntrs = [contours_points[i] for i in contour_df.index]

        res = np.zeros(new_image.shape, "uint8")
        cv2.drawContours(res, cntrs, -1, 255, 1)

        filled_mask = ndi.morphology.binary_fill_holes(res)

        x_mask.append(filled_mask)

    return np.array(x_mask, dtype=np.uint8)


def pre_processing_1(stack, method="0"):
    """

    Calls a method to find the brain segmentation

    Args:
        stack (array_like): all slices of a DICOM stacked in order
        method (str): name of the method to use

    Returns:

    """
    return {
        "0": method_0,
        "watershed": method_watershed,
        "harealength": method_harealength,
        "histcomp": method_histcomp,
        "histcomp_halc": method_histcomp_halc,
    }[method](stack)


def get_segmentation(dcm_slice):
    """

    Finds the blood segmentation of a slice

    Args:
        dcm_slice (array_like): slice of a DICOM file

    Returns:
        array_like: binary blood mask

    """
    median_img = cv2.medianBlur(dcm_slice, 5)
    color_img = cv2.cvtColor(median_img, cv2.COLOR_GRAY2BGR)
    shifted_img = cv2.pyrMeanShiftFiltering(
        color_img,
        sp=21,
        sr=51,
        maxLevel=1,
        termcrit=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 5, 1),
    )
    shifted_img_gray = cv2.cvtColor(shifted_img, cv2.COLOR_BGR2GRAY)
    _, stdev_value = cv2.meanStdDev(
        shifted_img_gray, (shifted_img_gray > 0).astype("uint8")
    )
    hist = cv2.calcHist(
        [shifted_img_gray],
        [0],
        (shifted_img_gray > 0).astype("uint8"),
        [256],
        [10, 256],
    )

    val_mean = np.where(hist == hist.max())
    val_mean = val_mean[0][-1] + 10
    limiar_min = round(val_mean + (0.5 * stdev_value[0][-1]))
    limiar_max = round(val_mean + (3 * stdev_value[0][-1]))

    # WATERSHED SEGMENTATION
    distance = ndi.distance_transform_edt(shifted_img_gray)
    mask_img2 = np.zeros(shifted_img.shape[:2], np.uint8)
    mask_img2sal = np.zeros(shifted_img.shape[:2], np.uint8)
    newmask2 = shifted_img_gray
    foreground2, background2 = 1, 2
    mask_img2[newmask2 <= limiar_min] = background2
    mask_img2[(newmask2 > limiar_min) & (newmask2 <= limiar_max)] = foreground2
    labels = watershed(-1 * distance, mask_img2, mask=shifted_img_gray)
    mask_img2sal[labels == foreground2] = 255

    return np.array(mask_img2sal, dtype=np.uint8)


def pre_processing_2(masked, ret):
    """

    Finds the blood segmentation mask for a whole DICOM exam

    Args:
        masked (array_like): DICOM voxel of the brain without bones
        ret (str): type of return
            'labeled': each pixel is assigned to a class
            'mask': all the pixels have the same value

    Returns:
        array_like: voxel of the blood masks

    """
    masked = masked.astype("uint8")

    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    reslist = list()

    for i in range(masked.shape[0]):
        segmented = get_segmentation(masked[i])

        mask = cv2.morphologyEx(segmented, cv2.MORPH_OPEN, kernel5)
        mask = cv2.dilate(mask, kernel3, iterations=1)

        labels = measure.label(mask, background=0)
        labeled = label2rgb(
            labels, image=mask, bg_label=0, bg_color=(0, 0, 0)
        ).astype("uint8")
        labeled = img_as_ubyte(labeled)

        if ret == "labeled":
            reslist.append(labeled)
        elif ret == "mask":
            reslist.append(mask)
        else:
            raise Exception("Must specify return type")

    return np.stack(reslist)
