import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    """
    Process a file to calculate region of interest (ROI) properties and write
    the results to a CSV file.

    This function reads a NIfTI file containing a region of interest (ROI),
    calculates its volume and surface area properties, and writes the results
    to a CSV file using the provided `csv.DictWriter` object.

    Parameters
    ----------
    file_data : object
        An object containing information about the file, including the file
        path, hemisphere, and structure.
    writer : csv.DictWriter
        A CSV writer object used to write the ROI properties to the CSV file.

    Returns
    -------
    None

    Notes
    -----
    - The `file_data` parameter should contain attributes `path`, `hemisphere`,
      and `structure`.
    - The ROI is extracted from the NIfTI file using the `read_nifti_file`
      function.
    - The volume and surface area of the ROI are calculated using the
      `calculate_roi_properties` function.
    - If an exception occurs during calculation, `volume` and `surface_area`
      are set to `None`.
    - The calculated properties are written to the CSV file using the provided
      `writer` object.
    """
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
    """
    Extract statistics from NIfTI files in multiple directories and write to a
    CSV file.

    This function traverses through multiple root directories, searches for
    NIfTI files, extracts statistics from them, and writes the results to a
    CSV file using the provided `csv.DictWriter` object. The processing of
    NIfTI files is parallelized using ThreadPoolExecutor.

    Parameters
    ----------
    root_dirs : list
        A list of root directories to search for NIfTI files.
    dict_writer : csv.DictWriter
        A CSV writer object used to write the extracted statistics to the CSV
        file.

    Returns
    -------
    None

    Notes
    -----
    - Each root directory specified in `root_dirs` is traversed recursively to
      search for NIfTI files.
    - For each NIfTI file found, statistics are extracted and stored as
      `DataModel` objects in the `data` list.
    - The `DataModel` objects contain information about the structure,
      hemisphere, and file path of each NIfTI file.
    - The `process_file` function is executed in parallel using
      ThreadPoolExecutor to process each NIfTI file concurrently.
    """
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
