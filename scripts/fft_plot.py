from typing import Union

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.fftpack import fft, fftfreq, fftn

from finep_alzheimer.utils.utils import (
    ndarray_to_sitk,
    normalize_0_255_uint8,
    sitk_to_ndarray,
)


def background_stripping(
    src: Union[np.ndarray, sitk.Image]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Performs background stripping on a 3D image to separate the
    foreground.

    Parameters
    ----------
    src : Union[np.ndarray, sitk.Image]
        The input 3D image as a NumPy array or SimpleITK Image.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing the segmented image and the head mask as
        NumPy arrays.
    """
    raw, img = ndarray_to_sitk(src=src, dtype=sitk.sitkFloat32)
    transformed = sitk.LiThreshold(img, 0, 1)
    transformed = sitk.BinaryMorphologicalClosing(
        image1=transformed, kernelRadius=(3, 3, 3)
    )
    head_mask = sitk.BinaryFillhole(transformed)
    segmented_img = sitk.Mask(image=raw, maskImage=head_mask)

    return sitk_to_ndarray(segmented_img), sitk_to_ndarray(head_mask)


nifti_img = nib.load(
    "/home/andre/Downloads/Imagens_Hani/Imagens Boas/OAS30194d6605orig_nu.nii.gz"
)
nifti_data = nifti_img.get_fdata()
segmented_image, head_mask = background_stripping(nifti_data)

masked_image = head_mask * nifti_data
background = nifti_data - masked_image

background = background[:, :, 128]
# The FFT of the signal
sig_fft = fft(background)
# And the power (sig_fft is of complex dtype)
power = np.abs(sig_fft)
power_db = 20 * np.log10(power + 1e-6)
rows_to_remove = np.all(np.isinf(power_db), axis=1)
power_db = power_db[~rows_to_remove]

# Find unique rows and their indices
unique_rows, unique_indices = np.unique(power_db, axis=0, return_index=True)

# Get indices of non-unique rows
non_unique_indices = np.setdiff1d(np.arange(len(power_db)), unique_indices)

# Remove non-unique rows
power_db = np.delete(power_db, non_unique_indices, axis=0)
# The corresponding frequencies
sample_freq = fftfreq(background.size)
peak_freq = sample_freq[power.argmax()]
print(peak_freq)
num_lines = min(len(sample_freq), len(power))
print(num_lines)

for i in range(256):
    # # Plot the FFT power
    plt.figure(figsize=(10, 4))
    plt.plot(sample_freq[:256] * 256, power_db[i, :256])
    plt.xlabel(
        "Frequency [cicles / row]"
    )  # se multiplicar por 256 teremos ciclos por linha
    plt.ylabel("power dB")
    plt.title(f"FFT {i}")
    plt.show()
