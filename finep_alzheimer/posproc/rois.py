import concurrent.futures
import csv
import logging
import os
from typing import Literal, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel
from skimage import measure

from finep_alzheimer.utils.labels import label_lookups, labels
from finep_alzheimer.utils.nifti import read_nifti_file, save
from finep_alzheimer.utils.utils import get_project_root


class RoiStructure(BaseModel):
    structure: str
    hemisphere: str
    data: np.ndarray

    class Config:
        # Used to allow np.ndarray type
        arbitrary_types_allowed = True


class RoiCanNotBeExtracted(Exception): ...


def save_statistics(
    data: dict,
    filename: str = "statistics_dataset.csv",
    output_dir: str = get_project_root(),
) -> None:
    """
    Saves statistical data to a CSV file.

    Parameters
    ----------
    data : dict
        The statistical data to be saved. Should contain the following keys:
        "hip_vol_l", "hip_wid_l", "hip_len_l", "hip_hei_l", "hip_area_l",
        "hip_vol_r", "hip_wid_r", "hip_len_r", "hip_hei_r", "hip_area_r",
        "age", "gender", and "AD".
    filename : str, optional
        The filename of the CSV file, by default "statistics_dataset.csv".
    output_dir : str, optional
        The output directory to save the CSV file, by default the project root.

    Returns
    -------
    None
        Nothing is returned, data is saved to the specified CSV file.
    """
    fields = [
        "subject",
        "session",
        "age",
        "gender",
        "hip_vol_l",
        "hip_wid_l",
        "hip_len_l",
        "hip_hei_l",
        "hip_area_l",
        "hip_vol_r",
        "hip_wid_r",
        "hip_len_r",
        "hip_hei_r",
        "hip_area_r",
        "ent_vol_l",
        "ent_wid_l",
        "ent_len_l",
        "ent_hei_l",
        "ent_area_l",
        "ent_vol_r",
        "ent_wid_r",
        "ent_len_r",
        "ent_hei_r",
        "ent_area_r",
        "AD",
    ]
    if not os.path.exists(os.path.join(output_dir, filename)):
        empty = pd.DataFrame(columns=fields)
        empty.to_csv(os.path.join(output_dir, filename), index=False)
        del empty

    try:
        with open(os.path.join(output_dir, filename), "a") as file:
            row_writer = csv.DictWriter(file, fieldnames=fields)
            row_writer.writerow(data)
    except Exception as e:
        print(e)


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
        The volume, width, length, height, and surface area of the
        segmented region.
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
        volume, width, length, height, and surface area of the segmentedregion.
    """
    label = label_lookups(structure, hemisphere)
    test_cond = np.in1d(src, label).reshape(src.shape)
    roi = np.where(test_cond, 1, 0)
    print(roi.max(), roi.min())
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


def extract_rois_and_infos(
    src: np.ndarray,
    atlas_dir: str,
    header,
    affine: np.ndarray = None,
    hemispheres: list[str] = ["left", "right"],
    labels: list[str] = ["entorhinal", "Hippocampus", "parahippocampal"],
):
    """
    Extract ROIs (Regions of Interest) and associated information from a source image.

    This function extracts ROIs and associated information from a source image,
    such as volume and surface area, for specified labels and hemispheres. It
    iterates over the labels and hemispheres to segment each ROI, calculate
    its volume and surface area, and store the extracted data in a dictionary.

    Parameters
    ----------
    src : np.ndarray
        The source 3D numpy array representing the image.
    atlas_dir : str
        The directory path to save the extracted ROIs.
    header : Any
        The header information associated with the image.
    affine : np.ndarray, optional
        The affine transformation matrix, by default None.
    hemispheres : list[str], optional
        The list of hemispheres to consider, by default ["left", "right"].
    labels : list[str], optional
        The list of labels representing ROIs to extract, by default
        ["entorhinal", "Hippocampus", "parahippocampal"].

    Returns
    -------
    dict
        A dictionary containing the extracted data for each ROI and hemisphere.

    Notes
    -----
    - ROIs are segmented for each specified label and hemisphere using the
      `segment_roi` function.
    - Volume and surface area are calculated for each segmented ROI.
    - Extracted data is stored in a dictionary with keys representing the
      volume and surface area for each ROI and hemisphere.
    - If segmentation fails for any ROI or hemisphere, an error message is
      printed, and processing continues.
    """
    data = dict()
    for _roi in labels:
        for hemisphere in hemispheres:
            try:
                (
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
                ) = segment_roi(src=src, structure=_roi, hemisphere=hemisphere)
                portion_data = {
                    f"{_roi[:3].lower()}_vol_{hemisphere[0]}": volume,
                    f"{_roi[:3].lower()}_area_{hemisphere[0]}": surface_area,
                }
                data.update(portion_data)
                # save(
                #     src=roi,
                #     filename=(_roi + ".nii.gz"),
                #     header=header,
                #     affine=affine,
                #     suffix=hemisphere,
                #     filepath=atlas_dir,
                # )
                print(data)
            except Exception as e:
                print(e)
                continue
    return data


def roi_extractor(
    src: np.ndarray,
    structure: str,
    hemisphere: Literal["left", "right", "both"],
) -> RoiStructure:
    """
    Extract a region of interest (ROI) from the source image.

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
    RoiStructure object, this object is a pydantic class BaseModel,
        with values structure:str, hemisphere:str and data:np.ndarray
    """
    label = label_lookups(structure, hemisphere)
    test_cond = np.in1d(src, label).reshape(src.shape)
    try:
        roi = np.where(test_cond, 1, 0)
    except Exception:
        del label, test_cond, roi
        raise RoiCanNotBeExtracted(
            (
                "The region of interesting precentral in portion "
                "right could not be extracted"
            )
        )
    else:
        roi_info = RoiStructure(
            structure=structure, hemisphere=hemisphere, data=roi
        )
    return roi_info


def multi_rois_extractor(
    atlas: np.ndarray,
    structure: Union[str, list],
    hemisphere: Literal["left", "right", "both"],
    num_workers: int = 4,
) -> list:
    """
    Extract multiple regions of interest (ROIs) from an atlas image.

    This function extracts multiple ROIs from an atlas image using parallel
    processing. It allows specifying multiple structures and hemispheres for
    extraction. The extraction is performed concurrently using multiple
    workers to enhance performance.

    Parameters
    ----------
    atlas : np.ndarray
        The atlas image represented as a 3D numpy array.
    structure : Union[str, list]
        The structure(s) of interest to extract. Can be a single structure
        name, a list of structure names, or 'all'/'All' to extract all
        available structures, by default 'all'.
    hemisphere : Literal["left", "right", "both"]
        The hemisphere(s) of interest to extract. Options are 'left', 'right',
        or 'both' to extract ROIs from the left hemisphere, right hemisphere,
        or both hemispheres, respectively, by default 'both'.
    num_workers : int, optional
        The number of parallel workers to use for extraction, by default 4.

    Returns
    -------
    list
        A list containing the extracted ROIs.

    Notes
    -----
    - If `structure` is specified as 'all' or 'All', all available structures
      will be extracted.
    - If `hemisphere` is specified as 'all' or 'All', ROIs will be extracted
      from both hemispheres.
    - Extraction is performed concurrently using multiple workers to enhance
      performance.
    - Each ROI extraction is logged with corresponding success or failure
      messages.
    - Any errors encountered during extraction are logged as critical errors.
    """
    if isinstance(structure, str):
        if structure in ["all", "All"]:
            structure = labels
        else:
            structure = [structure]
    if isinstance(hemisphere, str):
        if hemisphere in ["all", "All"]:
            hemisphere = ["right", "left", "both"]
        else:
            hemisphere = [hemisphere]

    rois = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers
    ) as executor:
        futures = []
        for _roi in structure:
            for hemi in hemisphere:
                future = executor.submit(
                    roi_extractor,
                    src=atlas,
                    structure=_roi,
                    hemisphere=hemi,
                )

                futures.append(future)

            for future in concurrent.futures.as_completed(futures):
                try:
                    roi = future.result()
                except Exception as e:
                    print(e)
                    logging.critical(
                        f"The region of interest {_roi} in portion "
                        f"{hemi} could not be extracted"
                    )
                    logging.debug(f"With error: {e}")
                else:
                    rois.append(roi)
                    logging.info(
                        f"The region of interest {_roi} in portion "
                        f"{hemi} was extracted successfully"
                    )

    return rois


if __name__ == "__main__":
    from copy import deepcopy

    from finep_alzheimer.utils.labels import labels

    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    root_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/"
        + "finep_alzheimer/notebooks/data/output"
    )
    # atlas_name = "aseg.auto_noCCseg.mgz"
    atlas_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/FastSurfer/sub-OAS30212/fs_d4255/mri"
    data = []
    for root, dirs, files in os.walk(root_dir):
        for name in files:
            if name == atlas_name:
                cut = root.split(os.sep)[-3:]
                file = os.path.join(root, name)
                subject = cut[0].split("-")[-1]
                session = int(cut[1].split("_")[-1].split("d")[-1])
                data.append(
                    {
                        "subject": subject,
                        "session": session,
                        "file": file,
                        "root": root,
                    }
                )

    full_path = src = os.path.join(atlas_dir, atlas_name)
    hdr, atlas, affine = read_nifti_file(
        src=os.path.join(atlas_dir, atlas_name), return_affine=True
    )
    hdr, atlas = read_nifti_file(src=os.path.join(atlas_dir, atlas_name))

    lbs = ["parahippocampal"]
    # lbs = deepcopy(labels)
    # for lb in ["entorhinal", "Hippocampus"]:
    #     lbs.remove(lb)

    extract_rois_and_infos(
        src=atlas,
        atlas_dir=atlas_dir,
        header=hdr,
        labels=lbs,
    )
