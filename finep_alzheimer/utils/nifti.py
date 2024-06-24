import itertools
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


def conform_and_normalize_nifti_image(src: nib.Nifti1Image) -> nib.Nifti1Image:
    """
    Conform and normalize a NIfTI image.

    This function conforms the input NIfTI image to the dimensions 256x256x256
    with nearest-neighbor interpolation, normalizes the voxel intensity values
    to the range 0-255, and returns the processed image as a NIfTI image with
    uint8 data type.

    Parameters
    ----------
    src : nib.Nifti1Image
        The source NIfTI image to be conformed and normalized.

    Returns
    -------
    nib.Nifti1Image
        The conformed and normalized NIfTI image.

    Raises
    ------
    Exception
        If any error occurs during the conforming or normalization process.

    Notes
    -----
    - The input image is conformed to the dimensions 256x256x256 using
      nearest-neighbor interpolation.
    - The voxel intensities are normalized to the range 0-255 with data type
      uint8.
    """
    try:
        norm_voxel = conform(src, order=0)
        img = norm_voxel.get_fdata()
        norm_img = normalize_0_255_uint8(src=img)
        nft_image = nib.Nifti1Image(norm_img, affine=norm_voxel.affine)

    except Exception as e:
        logging.warning("The conform process raised an error")
        logging.error(e)
        raise e

    else:
        logging.info(
            "The image was conformed to dimensions 256x256x256 and normalized "
            "between 0-255 uint8"
        )
        return nft_image


def read_nifti_file(
    src: str, return_affine: bool = False, normalize: bool = False
) -> tuple:
    """
    Reads a NIfTI file and returns the header and image data.

    Parameters
    ----------
    src : str
        The path to the NIfTI file.
    return_affine : bool, optional
        Whether to return the affine matrix or not. Defaults to False.
    normalize : bool, optional
        Whether to normalize the image or not. Defaults to True.

    Returns
    -------
    tuple
        A tuple containing the header and image data.
        If return_affine is True, the tuple also contains the affine matrix.
    """
    raw = nib.load(src)
    if normalize:
        normalized = conform_and_normalize_nifti_image(src=raw)
        header, img = normalized.header, normalized.get_fdata()
        affine = normalized.affine
    else:
        header, img = raw.header, raw.get_fdata()
        affine = raw.affine

    if return_affine:
        return header, img, affine
    return header, img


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


def extract_subcortical_region(data, label_to_extract):

    # Create a mask for the desired label
    mask = data == label_to_extract

    # Apply the mask to extract the desired region
    extracted_region = np.zeros_like(data)
    extracted_region[mask] = data[mask]

    return extracted_region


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


def find_first_white_slice(data):
    # Iterate through slices
    for i in range(data.shape[2]):
        # Extract the slice
        slice_data = data[:, :, i]

        # Check if the slice has any white region (assuming white as value 1)
        if np.any(slice_data == 1):
            return (
                i  # Returning the index of the first slice with a white region
            )
    return None  # Return None if no slice with a white region is found


def find_last_white_slice(data):

    # Iterate through slices in reverse
    for i in range(data.shape[2] - 1, -1, -1):
        # Extract the slice
        slice_data = data[:, :, i]

        # Check if the slice has any value greater than 1
        if np.any(slice_data == 1):
            return i  # Returning the index of the last slice with a value greater than 1
    return None  # Return None if no slice with a value greater than 1 is found


class NiftiTransposer:
    """
    A class to transpose NIfTI images and adjust their affine matrices.

    Parameters
    ----------
    nifti_path : str
        Path to the NIfTI file to be transposed.

    Attributes
    ----------
    nifti_path : str
        Path to the NIfTI file.
    img : nib.Nifti1Image
        Loaded NIfTI image.
    data : numpy.ndarray
        Data array of the NIfTI image.
    affine : numpy.ndarray
        Affine matrix of the NIfTI image.
    axis_permutations : list of tuple
        List of all possible permutations of the axes (0, 1, 2).

    Methods
    -------
    transpose_and_adjust_affine(axes)
        Transpose the data array and adjust the affine matrix according
        to the specified axes permutation.
    save_transposed_images(output_dir)
        Save NIfTI images for all possible axes permutations to the specified
        output directory.
    process(output_dir)
        Process the NIfTI file by saving all transposed images to the output
        directory.
    """

    def __init__(self, nifti_path):
        """
        Initialize the NiftiTransposer with a NIfTI file path.

        Parameters
        ----------
        nifti_path : str
            Path to the NIfTI file to be transposed.
        """
        self.nifti_path = nifti_path
        self.img = nib.load(nifti_path)
        self.data = self.img.get_fdata()
        self.affine = self.img.affine
        self.axis_permutations = list(itertools.permutations(range(3)))

    def transpose_and_adjust_affine(self, axes):
        """
        Transpose the data array and adjust the affine matrix.

        Parameters
        ----------
        axes : tuple of int
            A permutation of the axes (e.g., (1, 0, 2)).

        Returns
        -------
        new_data : numpy.ndarray
            The transposed data array.
        new_affine : numpy.ndarray
            The adjusted affine matrix.
        """
        new_data = np.transpose(self.data, axes)

        new_affine = np.copy(self.affine)
        new_affine[:3, :3] = self.affine[:3, :3][list(axes), :]
        new_affine[:3, 3] = self.affine[:3, 3][list(axes)]

        return new_data, new_affine

    def save_transposed_images(self, output_dir):
        """
        Save NIfTI images for all possible axes permutations.

        Parameters
        ----------
        output_dir : str
            Directory where the transposed images will be saved.
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for axes in self.axis_permutations:
            new_data, new_affine = self.transpose_and_adjust_affine(axes)
            output_path = os.path.join(output_dir, f"transposed_{axes}.nii")
            new_img = nib.Nifti1Image(new_data, new_affine)
            nib.save(new_img, output_path)
            print(f"Saved: {output_path}")

    def process(self, output_dir) -> None:
        """
        Process the NIfTI file by saving all transposed images.

        Parameters
        ----------
        output_dir : str
            Directory where the transposed images will be saved.
        """
        self.save_transposed_images(output_dir)


if __name__ == "__main__":
    for root, folders, files in os.walk(
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/30899",
        topdown=True,
    ):
        for file in files:
            if file.endswith(".mgz"):
                mgz2nii(mgz_path=os.path.join(root, file), output_path=root)
