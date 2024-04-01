import logging
import os
from typing import Literal, Union

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from nibabel.processing import conform

from finep_alzheimer.utils.utils import (
    add_suffix_to_filename,
    normalize_0_255_uint8,
    sitk_to_ndarray,
)


def read_nifti_file(src: str, return_affine: bool = False):
    """
    Reads a NIfTI file and returns the header and image data.

    Parameters
    ----------
    src : str
        The path to the NIfTI file.
    return_affine : bool, optional
        Whether to return the affine matrix or not. Defaults to False.

    Returns
    -------
    tuple
        A tuple containing the header and image data.
        If return_affine is True, the tuple also contains the affine matrix.
    """
    raw = nib.load(src)
    raw_header = raw.header
    raw_img = raw.get_fdata()

    if return_affine:
        return (raw_header, raw_img, raw.affine)
    return (raw_header, raw_img)


def read_nifti_slice(
    src: np.ndarray,
    slice: int,
    axis: Literal["x", "y", "z"] = "x",
    use_mid_slice: bool = False,
):
    """
    Extracts a slice from a 3D NumPy array representing a NIfTI image.

    Parameters
    ----------
    src : np.ndarray
        The input 3D NumPy array representing the NIfTI image.
    slice : int
        The index of the slice to extract.
    axis : {"x", "y", "z"}, optional
        The axis along which to extract the slice. Defaults to "x".
    use_mid_slice : bool, optional
        Whether to use the middle slice as a reference. Defaults to False.

    Returns
    -------
    np.ndarray
        The extracted 2D slice.

    Raises
    ------
    ValueError
        If the axis is not one of "x", "y", or "z".
    """
    if axis not in ["x", "y", "z"]:
        raise ValueError("The axis must be one of x, y, or z")

    target_slice = slice

    if use_mid_slice:
        if axis == "x":
            mid_slice = src.shape[0] // 2
            target_slice += mid_slice
            slice_img = src[target_slice, :, :]
        elif axis == "y":
            mid_slice = src.shape[1] // 2
            target_slice += mid_slice
            slice_img = src[:, target_slice, :]
        else:
            mid_slice = src.shape[2] // 2
            target_slice += mid_slice
            slice_img = src[:, :, target_slice]

    return slice_img


def conform_and_normalize_nifti_image(
    filepath: str, filename: str, subject_id: str, output_base_dir: str
):
    try:
        raw_data = nib.load(filepath)
        norm_voxel = conform(raw_data, order=0)

        img = norm_voxel.get_fdata()
        norm_img = normalize_0_255_uint8(src=img)

        new_dir_path = os.path.join(output_base_dir, subject_id)
        os.makedirs(new_dir_path, exist_ok=True)

        nft_image = nib.Nifti1Image(norm_img, affine=norm_voxel.affine)

        image_final_path = os.path.join(new_dir_path, filename)
        nib.save(nft_image, image_final_path)

        logging.info(f"The file {filename} is OK")

    except Exception as e:
        logging.warning(f"The file {filename} raised the error")
        logging.error(e)


def mgz2nii(mgz_path: str, output_path: str = ".") -> str:
    """
    Converts a FreeSurfer MGZ file to NIfTI format.

    Parameters
    ----------
    mgz_path : str
        The path to the MGZ file.
    output_path : str, optional
        The output path to save the NIfTI file. Defaults to ".".

    Returns
    -------
    str
        The path to the converted NIfTI file.
    """
    mgz_name = mgz_path.split("/")[-1]
    nii_name = mgz_name.replace(".mgz", ".nii.gz")
    nii_full_path = os.path.join(output_path, nii_name)

    try:
        mgz_file = nib.load(mgz_path)
        nii_data = mgz_file.get_fdata()
        nii_img = nib.Nifti1Image(nii_data, mgz_file.affine, mgz_file.header)
        nib.save(nii_img, nii_full_path)
    except Exception as e:
        print(e)
    else:
        return nii_full_path


def save(
    src: Union[np.ndarray, sitk.Image],
    filename: str,
    header: nib.Nifti1Header,
    affine: np.ndarray,
    suffix: str = None,
    filepath: str = None,
) -> str:
    """
    Saves a NumPy array or SimpleITK Image as a NIfTI file.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input NumPy array or SimpleITK Image.
    filename : str
        The name of the output file.
    header : nib.Nifti1Header
        The NIfTI header.
    affine : np.ndarray
        The affine transformation matrix.
    suffix : str, optional
        The suffix to append to the filename. Defaults to None.
    filepath : str, optional
        The output directory to save the file. Defaults to None.

    Returns
    -------
    str
        The path to the saved NIfTI file.

    Raises
    ------
    ValueError
        If the src is not of types np.ndarray or sitk.Image.
    """
    if filepath:
        if not os.path.exists(filepath):
            os.makedirs(filepath, exist_ok=True)

    if isinstance(src, sitk.Image):
        nifti = nib.Nifti1Image(
            sitk_to_ndarray(src), header=header, affine=affine
        )
    elif isinstance(src, np.ndarray):
        nifti = nib.Nifti1Image(src, header=header, affine=affine)
    else:
        raise ValueError("src must be of types np.ndarray or sitk.Image")

    if suffix:
        filename = add_suffix_to_filename(filename=filename, suffix=suffix)

    if filepath:
        full_img_path = os.path.join(filepath, filename)
    else:
        full_img_path = filename

    try:
        nib.save(img=nifti, filename=full_img_path)
    except Exception as e:
        print(e)
    else:
        print(f"Done. {filename} stored at {filepath}")

    return full_img_path


async def save_async(
    src: Union[np.ndarray, sitk.Image],
    filename: str,
    header: nib.Nifti1Header,
    affine: np.ndarray,
    suffix: str = None,
    filepath: str = None,
) -> str:
    """
    Saves a NumPy array or SimpleITK Image as a NIfTI file.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input NumPy array or SimpleITK Image.
    filename : str
        The name of the output file.
    header : nib.Nifti1Header
        The NIfTI header.
    affine : np.ndarray
        The affine transformation matrix.
    suffix : str, optional
        The suffix to append to the filename. Defaults to None.
    filepath : str, optional
        The output directory to save the file. Defaults to None.

    Returns
    -------
    str
        The path to the saved NIfTI file.

    Raises
    ------
    ValueError
        If the src is not of types np.ndarray or sitk.Image.
    """
    if filepath:
        if not os.path.exists(filepath):
            os.makedirs(filepath, exist_ok=True)

    if isinstance(src, sitk.Image):
        nifti = nib.Nifti1Image(
            sitk_to_ndarray(src), header=header, affine=affine
        )
    elif isinstance(src, np.ndarray):
        nifti = nib.Nifti1Image(src, header=header, affine=affine)
    else:
        raise ValueError("src must be of types np.ndarray or sitk.Image")

    if suffix:
        filename = add_suffix_to_filename(filename=filename, suffix=suffix)

    if filepath:
        full_img_path = os.path.join(filepath, filename)
    else:
        full_img_path = filename

    try:
        nib.save(img=nifti, filename=full_img_path)
    except Exception as e:
        print(e)
    else:
        print(f"Done. {filename} stored at {filepath}")

    return full_img_path


if __name__ == "__main__":
    for root, folders, files in os.walk(
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/30899",
        topdown=True,
    ):
        for file in files:
            if file.endswith(".mgz"):
                mgz2nii(mgz_path=os.path.join(root, file), output_path=root)
