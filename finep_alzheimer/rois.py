from typing import Literal

import numpy as np
from skimage import measure

from finep_alzheimer.utils.labels import label_lookups


def save_statistics(
    structure: str,
    hemisphere: str,
    volume: float,
    width: int,
    length: int,
    height: int,
    surface_area: float,
) -> None:
    """
    Saves the statistics of the segmented region.

    Parameters
    ----------
    structure : str
        The name of the segmented structure.
    hemisphere : str
        The hemisphere of the segmented structure.
    volume : float
        The volume of the segmented region.
    width : int
        The width of the bounding box.
    length : int
        The length of the bounding box.
    height : int
        The height of the bounding box.
    surface_area : float
        The surface area of the segmented region.

    Raises
    ------
    NotImplementedError
        If the function is not implemented yet.
    """


def calculate_roi_properties(
    roi: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    structure: str,
    hemisphere: str,
    voxel_spacing: tuple[int, int, int] = (1, 1, 1),
) -> tuple[float, int, int, int, float]:
    """
    Calculates the properties of the segmented region.

    Parameters
    ----------
    roi : np.ndarray
        The segmented region as a binary mask.
    verts : np.ndarray
        The vertices of the region's surface mesh.
    faces : np.ndarray
        The faces of the region's surface mesh.
    structure : str
        The name of the segmented structure.
    hemisphere : str
        The hemisphere of the segmented structure.
    voxel_spacing: tuple(int, int, int)
        The voxel's spacing in x, y and z coordinates

    Returns
    -------
    tuple[float, int, int, int, float]
        The volume, width, length, height, and surface area of the segmented region.
    """
    # Calculate volume
    volume = np.sum(roi) * np.prod(voxel_spacing)

    # Calculate bounding box dimensions
    min_coord = np.min(np.where(roi), axis=1)
    max_coord = np.max(np.where(roi), axis=1)
    width = max_coord[0] - min_coord[0]
    length = max_coord[1] - min_coord[1]
    height = max_coord[2] - min_coord[2]

    # Calculate surface area
    surface_area = measure.mesh_surface_area(verts, faces)

    str_struct = (
        f"--------- Statistical data ({structure} - {hemisphere}) ---------",
        f"volume: {volume}",
        f"width: {width}",
        f"length: {length}",
        f"height: {height}",
        f"surface area: {surface_area}",
        "-------------------------------------------------------------------",
    )
    print("\n".join(str_struct))

    return volume, width, length, height, surface_area


def segment_roi(
    src: np.ndarray,
    structure: str,
    hemisphere: Literal["left", "right", "both"],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    int,
    int,
    int,
    float,
]:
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
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int, int, float]
        A tuple containing the segmented ROI, vertices, faces, normals, values,
        volume, width, length, height, and surface area of the segmented region.
    """
    label = label_lookups(structure, hemisphere)
    test_cond = np.in1d(src, label).reshape(src.shape)
    roi = np.where(test_cond, 1, 0)
    verts, faces, normals, values = measure.marching_cubes(
        volume=roi, level=0, spacing=(1, 1, 1)
    )

    (
        volume,
        width,
        length,
        height,
        surface_area,
    ) = calculate_roi_properties(
        roi,
        verts=verts,
        faces=faces,
        structure=structure,
        hemisphere=hemisphere,
    )

    return (
        roi,
        verts,
        faces,
        normals,
        values,
        volume,
        width,
        length,
        height,
        surface_area,
    )


# def segment_roi(
#     src: np.ndarray,
#     structure: str,
#     hemisphere: Literal["left", "right", "both"],
# ):
#     label = label_lookups(structure, hemisphere)
#     test_cond = np.in1d(src, label).reshape(src.shape)
#     roi = np.where(test_cond, 1, 0)
#     verts, faces, normals, values = measure.marching_cubes(
#         volume=roi, level=0, spacing=(1, 1, 1)
#     )

#     return roi, verts, faces, normals, values
