import csv
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime

import numpy as np
from pydantic import BaseModel
from skimage import measure

from finep_alzheimer.utils.nifti import read_nifti_file


class DataModel(BaseModel):
    structure: str
    hemisphere: str
    path: str


def calculate_roi_properties(
    roi: np.ndarray,
    voxel_spacing: tuple[int, int, int] = (1, 1, 1),
) -> tuple[float, int, int, int, float]:
    """
    Calculates the properties of the segmented region.

    Parameters
    ----------
    roi : np.ndarray
        The segmented region as a binary mask.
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

    # Calculate surface area
    verts, faces, *_ = measure.marching_cubes(
        volume=roi, level=0, spacing=(1, 1, 1)
    )
    surface_area = measure.mesh_surface_area(verts, faces)

    return volume, surface_area


def process_file(file_data, writer: csv.DictWriter):
    _, roi = read_nifti_file(src=file_data.path)
    try:
        volume, surface_area = calculate_roi_properties(roi=roi)
        surface_area = round(surface_area, 4)
    except Exception:
        volume, surface_area = None, None
    finally:
        response = {
            "NVoxels": volume,
            "Hemisphere": file_data.hemisphere,
            "SurfaceArea": surface_area,
            "StructName": file_data.structure,
        }
    writer.writerow(response)


def stats_extractor(root_dirs: list, dict_writer: csv.DictWriter):
    data = []
    for _dir in root_dirs:
        for root, _, files in os.walk(_dir):
            for file_name in files:
                if "image" in file_name:
                    continue
                if file_name.endswith(".nii.gz"):
                    if "hpcr" in file_name:
                        hpcr, t_img, hemisphere = file_name.replace(
                            ".nii.gz", ""
                        ).split("_")
                        structure = f"{hpcr}_{t_img}"
                    else:
                        structure, hemisphere = file_name.replace(
                            ".nii.gz", ""
                        ).split("_")
                    data.append(
                        DataModel(
                            structure=structure,
                            hemisphere=hemisphere,
                            path=os.path.join(root, file_name),
                        )
                    )

    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(process_file, file_data, writer=dict_writer)
            for file_data in data
        ]
        for future in as_completed(futures):
            future.result()
