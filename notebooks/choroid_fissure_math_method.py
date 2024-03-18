import nibabel as nib
import numpy as np
from scipy import ndimage

# Load the NIfTI image
imagem = nib.load("james_mask_right_cut_4.nii.gz").get_fdata()
imagem_original = nib.load(
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/OAS30007/sub-OAS30007/fs_d0061/mri/orig_nu.mgz"
).get_fdata()

# Define the slice range
start_slice = 100
end_slice = 130

# Define the area threshold
area_threshold = 1000  # Adjust this threshold as needed
output_image = np.zeros_like(imagem)

# Iterate over the selected slice range
for slice_number in range(start_slice, end_slice + 1):
    # Choose the specific slice
    slice_data = imagem[:, :, slice_number]

    # Convert the slice to binary (0 or 1)
    binary_slice = np.logical_not(slice_data.astype(bool)).astype(int)
    # plt.figure()
    # plt.imshow(binary_slice, cmap = "gray")
    # plt.title(f"Binary - Slice {slice_number}")
    # plt.show()

    # Label connected regions (black holes)
    labeled_regions, num_features = ndimage.label(binary_slice)
    # plt.figure()
    # plt.imshow(labeled_regions)
    # plt.title(f"Labeled Regions - Slice {slice_number}")
    # plt.colorbar(label='Region Label')
    # plt.show()

    # Find the sizes of all labeled regions
    sizes = ndimage.sum(binary_slice, labeled_regions, range(num_features + 1))

    # Find the smallest label with area below the threshold
    eligible_labels = (
        np.where(sizes[1:] < area_threshold)[0] + 1
    )  # Exclude the background label (0)
    # Create a mask including only the smallest labeled region
    if eligible_labels is not None:
        num1 = labeled_regions.max()
        mask = labeled_regions == eligible_labels
        # Get the coordinates of non-zero points in the mask
        coordinates = np.argwhere(mask > 0)

        # Create a new binary image with points at the coordinates
        for x, y in coordinates:
            if imagem_original[x, y, slice_number] < 60:
                output_image[x, y, slice_number] = 1

        # Save the new NIfTI image for each slice
output_nifti = nib.Nifti1Image(
    output_image,
    affine=nib.load(
        "/home/enacom/Downloads/james_mask_right_cut_4.nii.gz"
    ).affine,
)
output_filename = f"/home/enacom/Downloads/teste_threshold.nii.gz"
nib.save(output_nifti, output_filename)
