import csv
import os
import re
from copy import deepcopy
from typing import Literal, Union

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk


def regex_path_match(path: str) -> tuple:
    """
    Extracts information from a given path using regular expressions.

    Parameters
    ----------
    path : str
        The path to extract information from.

    Returns
    -------
    tuple
        A tuple containing the extracted Subject ID, Session, and Run Number.
    """
    # Extract Subject ID
    subject_id = None
    subject_id_match = re.search(r"/sub-(OAS\d+)", path)
    if subject_id_match:
        subject_id = subject_id_match.group(1)

    # Extract Session
    # session_match = re.search(r"/ses-d(\d+)|/fs_d(\d+)/", path)
    # if session_match:
    #     session = session_match.group(1) or session_match.group(2)
    # else:
    # session = None
    session = None
    session_match = re.search(r"_ses(s{0,2})-([A-Za-z0-9]+)_", path)
    if session_match:
        session = session_match.group(2) if session_match else None
        session = session.replace("d", "") if "d" in session else session

    # Extract Run Number
    run_number_match = None
    run_number_match = re.search(r"_run-(\d{2})|/run-(\d{2})/", path)
    if run_number_match:
        run_number = run_number_match.group(1) or run_number_match.group(2)
    else:
        run_number = None

    return subject_id, session, run_number


def get_paths_and_params_from_subject_file(
    age: int,
    run: str,
    gender: int,
    session: str,
    subj_id: str,
    subj_path: str,
    output_dir: Union[str, None] = None,
    create_subdirs: bool = False,
) -> dict:
    """
    Extracts paths and parameters from a subject file path.

    Parameters
    ----------
    subj_path : str
        The path to the subject file.
    output_dir : Union[str, None], optional
        The output directory, by default None.
    create_subdirs : bool, optional
        Whether to create subdirectories, by default False.

    Returns
    -------
    dict
        A dictionary containing extracted paths and parameters.

    Raises
    ------
    ValueError
        If the input image is not a T1w Nifti file.
    """
    subj_abspath = os.path.abspath(subj_path)
    splitted = subj_abspath.split(os.sep)
    filename = splitted[-1]

    match (subj_id, session):
        # Caso 1: subj_id é None e session não é None
        case None, _ if session is not None:
            raise ValueError(
                "If the 'session' object is passed as a parameter, 'subj_id' is required."
            )

        # Caso 2: session é None e subj_id não é None
        case _, None if subj_id is not None:
            raise ValueError(
                "If the 'subj_id' object is passed as a parameter, 'session' is required."
            )

        # Caso 3: ambos subj_id e session são None
        case None, None:
            subj_id, session, run = regex_path_match(subj_path)
            # Verificar se subj_id ou session continuam sendo None após regex_path_match
            if subj_id is None or session is None:
                raise ValueError(
                    "If the Nifti file name is not in OASIS3 pattern, 'subject_id' and 'session' parameters are required."
                )

        # Caso 4: subj_id e session são diferentes de None (nenhuma ação específica)
        case _, _:
            pass

    dsession = "d" + session

    if output_dir is None or False:
        if f"/sub-{subj_id}/fs_{dsession}/" in subj_abspath:
            output_dir = subj_abspath.split(f"/sub-{subj_id}/fs_{dsession}/")[
                0
            ]
        else:
            output_dir = os.path.join(os.sep, *splitted[:-1])

    output_subj_dir = os.path.join(output_dir, f"sub-{subj_id}")
    if run:
        output_subj_dir = os.path.join(
            output_dir, f"sub-{subj_id}", f"run_{run}"
        )

    models_base_dir = os.path.join(get_project_root(), "models")
    output_dsession_dir = os.path.join(output_subj_dir, f"fs_{dsession}")
    output_mri_dir = os.path.join(output_dsession_dir, "mri")
    output_rois_dir = os.path.join(output_dsession_dir, "rois")
    output_hpcr_dir = os.path.join(output_dsession_dir, "hpcr")
    output_stats_dir = os.path.join(output_dsession_dir, "stats")
    output_preproc_dir = os.path.join(output_dsession_dir, "preproc")
    output_validation_dir = os.path.join(output_dsession_dir, "validation")

    if create_subdirs:
        for __dir in [
            output_subj_dir,
            output_dsession_dir,
            output_mri_dir,
            output_rois_dir,
            output_hpcr_dir,
            output_stats_dir,
            output_preproc_dir,
            output_validation_dir,
        ]:
            os.makedirs(__dir, exist_ok=True)

    return {
        "AGE": age,
        "GENDER": gender,
        "SUBJ_PATH": subj_path,
        "OUTPUT_DIR": output_dir,
        "FILENAME": filename,
        "SUBJ_ID": subj_id,
        "SESSION": session,
        "DSESSION": dsession,
        "RUN": run,
        "MODELS_BASE_DIR": models_base_dir,
        "OUTPUT_SUBJ_DIR": output_subj_dir,
        "OUTPUT_DSESSION_DIR": output_dsession_dir,
        "OUTPUT_MRI_DIR": output_mri_dir,
        "OUTPUT_ROIS_DIR": output_rois_dir,
        "OUTPUT_HPCR_DIR": output_hpcr_dir,
        "OUTPUT_STATS_DIR": output_stats_dir,
        "OUTPUT_PREPROC_DIR": output_preproc_dir,
        "OUTPUT_VALIDATION_DIR": output_validation_dir,
    }


def extract_fastsurfer_stats_strcutures_data(filepath: str) -> dict | None:
    # Initialize an empty dictionary to store the extracted information
    region_dict = {}
    # Open and read the stats file
    with open(filepath, "r") as file:
        struct_name_index = None
        for line in file:
            # Skip lines until the line starting with "ColHeaders"
            if struct_name_index is None:
                if "ColHeaders" not in line:
                    continue
                else:
                    # Read the column headers
                    col_headers = line.strip().split()[2:]
                    # Find the index of the "StructName" column
                    struct_name_index = col_headers.index("StructName")
                    continue

            # Read the data lines and populate the dictionary
            values = line.strip().split()
            region_name = values[struct_name_index]
            nvoxels = int(values[2])  # NVoxels column
            region_dict[region_name] = nvoxels

    if region_dict:
        return region_dict

    return None


def sitk_to_ndarray(src: sitk.Image) -> np.ndarray:
    """
    Converts a SimpleITK Image to a NumPy array.

    Parameters
    ----------
    src : sitk.Image
        The input SimpleITK Image.

    Returns
    -------
    np.ndarray
        The converted NumPy array.
    """
    img = sitk.GetArrayFromImage(src)
    return img


def ndarray_to_sitk(
    src: Union[np.ndarray, sitk.Image], dtype=sitk.sitkFloat32
) -> tuple[sitk.Image, sitk.Image]:
    """
    Converts a NumPy array or SimpleITK Image to SimpleITK Image.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input NumPy array or SimpleITK Image.
    dtype : int or sitk.PixelIDValueEnum, optional
        The desired pixel type of the output image.
        Defaults to sitk.sitkFloat32.

    Returns
    -------
    tuple[sitk.Image, sitk.Image]
        A tuple of the input image and the converted image.

    Raises
    ------
    ValueError
        If the src image is not of types numpy.ndarray or SimpleITK.Image.
    """
    if isinstance(src, np.ndarray):
        input_img = sitk.GetImageFromArray(src)
        converted = sitk.Cast(input_img, dtype)
    elif isinstance(src, sitk.Image):
        input_img = deepcopy(src)
        converted = sitk.Cast(src, dtype)
    else:
        raise ValueError(
            "The src image must be of types numpy.ndarray or"
            "SimpleITK.Image "
        )
    return input_img, converted


def normalize_neg1_to_1_float32(src: np.ndarray) -> np.ndarray:
    """
    Normalizes a NumPy array with values ranging from min to max to
    the range -1 to 1.

    Parameters
    ----------
    src : np.ndarray
        The input NumPy array.

    Returns
    -------
    np.ndarray
        The normalized NumPy array with values in the range -1 to 1.
    """
    min_value = np.min(src)
    max_value = np.max(src)

    normalized_array = 2 * (src - min_value) / (max_value - min_value) - 1

    return normalized_array.astype(np.float32)


def normalize_0_255_uint8(src: np.ndarray) -> np.ndarray:
    """
    Normalizes a NumPy array with values ranging from min to max
    to the range 0 to 255.

    Parameters
    ----------
    src : np.ndarray
        The input NumPy array.

    Returns
    -------
    np.ndarray
        The normalized NumPy array with values in the range 0 to 255.
    """
    res = cv2.normalize(
        src,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_32F,
    )
    res = res.astype(np.uint8)
    return res


def rotate_slice(
    src: np.ndarray, angle: float = 180, scale: float = 1.0
) -> np.ndarray:
    """
    Rotates a 2D NumPy array.

    Parameters
    ----------
    src : np.ndarray
        The input 2D NumPy array.
    angle : float, optional
        The rotation angle in degrees. Defaults to 180.
    scale : float, optional
        The scaling factor. Defaults to 1.0.

    Returns
    -------
    np.ndarray
        The rotated NumPy array.
    """
    (h, w) = src.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center=center, angle=angle, scale=scale)
    rotated = cv2.warpAffine(src=src, M=M, dsize=(w, h))

    return rotated


def add_suffix_to_filename(filename: str, suffix: str) -> str:
    """
    Takes a NIfTI filename and appends a suffix.

    Parameters
    ----------
    filename : str
        The NIfTI filename.
    suffix : str
        The suffix to append.

    Returns
    -------
    str
        The filename after appending the suffix.

    Raises
    ------
    RuntimeError
        If the filename has an unknown extension.
    """
    if filename.endswith(".nii"):
        result = filename.replace(".nii", f"_{suffix}.nii")
        return result
    elif filename.endswith(".nii.gz"):
        result = filename.replace(".nii.gz", f"_{suffix}.nii.gz")
        return result
    else:
        raise RuntimeError("filename with unknown extension")


def get_project_root() -> str:
    """
    Gets the project's root directory.

    Returns
    -------
    str
        The absolute path to the project's root directory.
    """
    current_dir = os.path.abspath(os.path.dirname(__file__))
    root = os.path.abspath(os.path.join(current_dir, "..", ".."))
    return root


def read_csv_generator():
    """
    Generator function to read rows from the CSV file.

    Yields
    ------
    pd.Series
        A row from the CSV file as a pandas Series.
    """
    df = pd.read_csv(os.path.join(get_project_root(), "OASIS3_DATA.csv"))
    for _, row in df.iterrows():
        yield row


def get_match_csv_line(target: str) -> pd.Series:
    """
    Finds and returns the matching row from the CSV file based on the target MR ID.

    Parameters
    ----------
    target : str
        The MR ID to match.

    Returns
    -------
    pd.Series
        The matching row from the CSV file as a pandas Series.
    """
    for row in read_csv_generator():
        if row["MR ID"] == target:
            return row


def apply_mask(src: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply a mask to a source array.

    This function applies a mask to the source array, creating an overlay
    where the mask is greater than zero. The overlay contains the values
    from the source array at the positions where the mask is greater than
    zero, and zeros elsewhere.

    Parameters
    ----------
    src : np.ndarray
        The source array to which the mask will be applied.
    mask : np.ndarray
        The mask array. The mask should have the same shape as the
        source array. Positions with values greater than zero in the mask
        will retain the corresponding values from the source array in the
        resulting overlay.

    Returns
    -------
    np.ndarray
        An array of the same shape as the source array, with values
        from the source array at positions where the mask is greater
        than zero, and zeros elsewhere.

    Notes
    -----
    Future versions of this function may support `sitk.Image` as input
    types for both the source and mask arrays.
    """
    overlay = np.zeros_like(src)
    overlay[mask > 0] = src[mask > 0]

    return overlay


def populate_metadata(metadata: list, settings: dict) -> list:
    """
    Populate metadata based on subject and session information from CSV files.

    This function reads demographic and MR sequence information from CSV files
    and updates the provided metadata list with values corresponding to the
    specified subject ID and session.

    Parameters
    ----------
    metadata : list
        A list where metadata information will be populated.
    settings : dict
        A dictionary containing settings including the subject ID and session.

    Returns
    -------
    list
        The updated metadata list with information populated from the CSV files.

    Notes
    -----
    - The CSV files should be located in the root of the "FINEP-Alzheimer"
      project folder.
    - The `settings` dictionary must include "SUBJ_ID" and "SESSION" keys.
    """
    # Find the CSV file in the root of the "FINEP-Alzheimer" folder
    project_root = get_project_root()
    csv_filename = "OASIS3_demographics.csv"
    csv_path = os.path.join(project_root, csv_filename)

    if os.path.exists(csv_path):
        # Read the CSV table containing subject information
        with open(csv_path, mode="r") as csv_file:
            csv_reader = csv.DictReader(csv_file)
            subject_info = None
            subj_id = settings["SUBJ_ID"]

            # Find the row with matching subject ID
            for row in csv_reader:
                if row["OASISID"] == subj_id:
                    subject_info = row
                    break

        if subject_info:
            if subject_info["GENDER"] == "1":
                metadata[3] = "# Biological_Sex = Female"
            elif subject_info["GENDER"] == "2":
                metadata[3] = "# Biological_Sex = Male"

            metadata[4] = f"# Laterality = {subject_info['HAND']}"
            metadata[5] = f"# Educational_Level = {subject_info['EDUC']}"
            metadata[6] = f"# Race = {subject_info['race']}"
            metadata[7] = (
                f"# Age = {int(float(subject_info['AgeatEntry']) + int(settings['SESSION']) // 365)}"
            )

    csv_filename_json = "OASIS3_MR_json.csv"
    csv_path_json = os.path.join(project_root, csv_filename_json)

    if os.path.exists(csv_path_json):
        # Read the second CSV table
        with open(csv_path_json, mode="r") as csv_file_json:
            csv_reader_json = csv.DictReader(csv_file_json)

            # Match subject and session day to find the corresponding row
            for row in csv_reader_json:
                if (
                    row["label"]
                    == f"{settings['SUBJ_ID']}_MR_d{settings['SESSION']}"
                ):
                    metadata[8] = (
                        f"# Magnetic_Field_Strength = {row['MagneticFieldStrength']} "
                    )

                    metadata[12] = (
                        f"# Sequence_Variant = {row['SequenceVariant']}"
                    )
                    metadata[13] = f"# Scan_Category = {row['scan category']}"
                    metadata[14] = f"# Echotime = {row['EchoTime']}"
                    metadata[15] = (
                        f"# Repetition_Time = {row['RepetitionTime']}"
                    )
                    metadata[16] = (
                        f"# Phase_Encoding = {row['AcquisitionMatrixPE']}"
                    )
                    break

    return metadata


# def get_match_csv_line(target: str):
#     df = pd.read_csv(os.path.join(get_project_root(), "OASIS3_DATA.csv"))
#     return df[df["MR ID"] == target]


def get_subject(
    sub: Literal["30035", "30089", "30939", "30959", "30964"] = "30035",
) -> str:
    return {
        "30035": (
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
            "dataset_oasis3_selected/sub-OAS30035/ses-d2218/"
            "anat/sub-OAS30035_ses-d2218_run-02_T1w.nii.gz"
        ),
        "30089": (
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
            "dataset_oasis3_selected/sub-OAS30899/ses-d1616/"
            "anat/sub-OAS30899_ses-d1616_T1w.nii.gz"
        ),
        "30939": (
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
            "dataset_oasis3_selected/sub-OAS30939/ses-d0483/"
            "anat/sub-OAS30939_ses-d0483_T1w.nii.gz"
        ),
        "30959": (
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
            "dataset_oasis3_selected/sub-OAS30959/ses-d4632/"
            "anat/sub-OAS30959_sess-d4632_T1w.nii.gz"
        ),
        "30964": (
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
            "dataset_oasis3_selected/sub-OAS30964/ses-d3870/"
            "anat/sub-OAS30964_ses-d3870_T1w.nii.gz"
        ),
    }[sub]


if __name__ == "__main__":
    # import nibabel as nib

    # import the BrainExtractor class
    # from brainextractor import BrainExtractor

    # output = (
    #     "/home/andre/gitworkspace/ENACOM/FINEP/"
    #     + "finep_alzheimer/notebooks/data/output/thresh"
    # )
    # bias = (
    #     "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
    #     + "dataset_oasis3_selected/sub-OAS30964/ses-d3870/"
    #     + "anat/sub-OAS30964_ses-d3870_T1w.nii.gz"
    # )
    # raw = get_subject(sub="30035")
    # raw_name = raw.split("/")[-1]
    # bias_name = bias.split("/")[-1]

    # read in the image file first
    # input_img = nib.load(bias)

    # create a BrainExtractor object using the input_img as input
    # we just use the default arguments here, but look at the
    # BrainExtractor class in the code for the full argument list
    # bet = BrainExtractor(img=input_img)

    # run the brain extraction
    # this will by default run for 1000 iterations
    # I recommend looking at the run method to see how it works
    # bet.run(iterations=5000)

    # save the computed mask out to file
    # bet.save_mask(
    #     os.path.join(
    #         output,
    #         "5000",
    #         "raw.nii.gz",
    #     )
    # )

    # value = get_match_csv_line(target="OAS30015_MR_d2004")
    # print(value)
    # print(type(value))

    values = get_paths_and_params_from_subject_file(
        subj_path="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30007/fs_d0061/mri/aparc.DKTatlas+aseg.deep.mgz",
        output_dir="/home/andre/OUTPUT",
    )
    print(values)
