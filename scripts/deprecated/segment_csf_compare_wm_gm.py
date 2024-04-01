import nibabel as nib
import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import deepcopy
from scipy import ndimage
import os
import csv

from scipy.stats import norm
from skimage.measure import marching_cubes
from sklearn.mixture import GaussianMixture as GMM

from finep_alzheimer.posproc.mass_parcelation import (
    calc_gaussian_intersection,
)

def calculate_white_volume(data):   
    white_volume = np.sum(data)
    white_volume = int(white_volume)
    return white_volume

def closing_mask_from_image(img):
    zero_mask = img != 0
    clean_img = img[zero_mask]

    g = GMM(n_components=3, covariance_type="tied", tol=0.001)
    g.fit(clean_img.reshape(-1, 1))
    weights = g.weights_
    means = g.means_
    covars = g.covariances_

    x_axis = img.flatten()
    x_axis.sort()

    x_division = [i for i in range(0, 256, 10)]

    plt.xticks(x_division)

    colors = ["red", "green", "blue", "pink", "purple"]

    for i, color in enumerate(colors[: len(means)]):
        plt.plot(
            x_axis,
            weights[i]
            * norm.pdf(x_axis, means[i], np.sqrt(covars[0])).ravel(),
            c=color,
        )

    

    inter1, inter2 = calc_gaussian_intersection(
        means=means, weights=weights, covars=covars, x_axis=x_axis
    )

    binary_mask = img <= inter1

    thresholded_image = img * binary_mask

    binary_csf = (thresholded_image > 0).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)   # You can adjust the size of the kernel as needed

    # Apply closing operation to fill holes in the binary mask
    closing_mask = cv2.morphologyEx(binary_csf, cv2.MORPH_CLOSE, kernel)

    return closing_mask


labels_gray_matter = [7.000e+00, 8.000e+00, 1.000e+01,
1.100e+01, 1.200e+01, 1.300e+01, 1.600e+01, 1.700e+01,
1.800e+01, 2.600e+01, 4.600e+01, 4.700e+01, 4.900e+01, 5.000e+00, 5.100e+01, 5.200e+01,
5.300e+01, 5.400e+01, 5.800e+01, 7.700e+01, 1.002e+03,
1.003e+03, 1.005e+03, 1.006e+03, 1.007e+03, 1.008e+03, 1.009e+03, 1.010e+03,
1.011e+03, 1.012e+03, 1.013e+03, 1.014e+03, 1.015e+03, 1.016e+03, 1.017e+03,
1.018e+03, 1.019e+03, 1.020e+03, 1.021e+03, 1.022e+03, 1.023e+03, 1.024e+03,
1.025e+03, 1.026e+03, 1.027e+03, 1.028e+03, 1.029e+03, 1.030e+03, 1.031e+03,
1.034e+03, 1.035e+03, 2.002e+03, 2.003e+03, 2.005e+03, 2.006e+03, 2.007e+03,
2.008e+03, 2.009e+03, 2.010e+03, 2.011e+03, 2.012e+03, 2.013e+03, 2.014e+03,
2.015e+03, 2.016e+03, 2.017e+03, 2.018e+03, 2.019e+03, 2.020e+03, 2.021e+03,
2.022e+03, 2.023e+03, 2.024e+03, 2.025e+03, 2.026e+03, 2.027e+03, 2.028e+03,
2.029e+03, 2.030e+03, 2.031e+03, 2.034e+03, 2.035e+03]

labels_white_matter = [2.000e+00, 4.100e+01]



def extract_subcortical_regions(data, labels_to_extract):

    mask = np.zeros_like(data)

    for label_to_extract in labels_to_extract:
        # Create a mask for the desired label
        label_mask = (data == label_to_extract)

        # Accumulate the mask for all labels
        mask = np.logical_or(mask, label_mask)

    # Apply the accumulated mask to extract the desired region
    extracted_region = np.zeros_like(data)
    extracted_region[mask] = data[mask]

    binary_masks =  (extracted_region>0).astype(np.uint8)

    return binary_masks

csv_file_path = '/home/michelle/FINEP/FINEP-Alzheimer/results_csf_wm_gm_44ID.csv'

main_folder = '/home/michelle/FINEP/OUTPUTS'

eye_folder = "/home/michelle/FINEP/OUTPUTS/csf_wm_gm_44ID"

results = []

for subject_folder in os.listdir(main_folder):
    print(subject_folder)
    try:
        if subject_folder.startswith('sub-OAS'):
            subject_id = subject_folder.replace('sub-', '')  # Extract numerical part
            subject_path = os.path.join(main_folder, subject_folder)
            for session_folder in os.listdir(subject_path):
                if session_folder.startswith('fs_d'):
                    print(session_folder)
                    session_id = session_folder.replace('fs_d', '')  # Extract numerical part
                    session_path = os.path.join(subject_path, session_folder, 'mri')
                    img_path = os.path.join(session_path, 'orig_nu.nii.gz')

                    atlas_path = os.path.join(session_path, 'aparc.DKTatlas+aseg.deep.mgz')

                    mask_path = os.path.join(session_path, 'mask.nii.gz')

                    atlas = nib.load(atlas_path)

                    img = nib.load(img_path)

                    mask = nib.load(mask_path)

                    atlas_data = atlas.get_fdata()

                    img_data = img.get_fdata()

                    mask_data = mask.get_fdata()

                    masked_mri = mask_data * img_data

                    masks_gray_matter = extract_subcortical_regions(data=atlas_data, labels_to_extract=labels_gray_matter)

                    masks_white_matter = extract_subcortical_regions(data=atlas_data, labels_to_extract=labels_white_matter)

                    all_masks = masks_gray_matter + masks_gray_matter

                    csf = closing_mask_from_image(img = masked_mri)

                    masks_gray_matter_nifti = nib.Nifti1Image(masks_gray_matter, affine=img.affine)
                    masks_white_matter_nifti = nib.Nifti1Image(masks_white_matter, affine=img.affine)
                    masks_all_matter_nifti = nib.Nifti1Image(all_masks, affine=img.affine)
                    masks_csf_nifti = nib.Nifti1Image(csf, affine=img.affine)

                    gray_matter_volume = calculate_white_volume(masks_gray_matter)

                    white_matter_volume = calculate_white_volume(masks_white_matter)

                    gray_white_matter_volume = calculate_white_volume(all_masks)

                    csf_volume = calculate_white_volume(csf)

                    subject_path_eye = os.path.join(eye_folder, subject_folder)
                    if not os.path.exists(subject_path_eye):
                        os.makedirs(subject_path_eye)

                        session_path = os.path.join(subject_path_eye, session_folder)

                        os.makedirs(session_path)
                    else:

                        session_path = os.path.join(subject_path_eye, session_folder)

                        os.makedirs(session_path)

                    mask_white_path = os.path.join(eye_folder, subject_folder, session_folder, "white_matter.nii.gz")

                    mask_gray_path = os.path.join(eye_folder, subject_folder, session_folder, "gray_matter.nii.gz")

                    mask_csf_path = os.path.join(eye_folder, subject_folder, session_folder, "CSF.nii.gz")

                    all_masks_path = os.path.join(eye_folder, subject_folder, session_folder, "white_gray_matter.nii.gz")

                    nib.save(masks_csf_nifti, mask_csf_path)
                    nib.save(masks_gray_matter_nifti, mask_gray_path)
                    nib.save(masks_all_matter_nifti, all_masks_path)
                    nib.save(masks_white_matter_nifti, mask_white_path)


                    # Append to results list
                    results.append([subject_id, session_id, gray_matter_volume, white_matter_volume, gray_white_matter_volume, csf_volume])

    except Exception as e:
        print(f"Error processing image: {e}")

# Save to CSV

with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Subject', 'Session', 'Volume_gm',"Volume_wm", "Volume_wm_gm", "Volume_csf"])
    writer.writerows(results)

print("CSV file created successfully.")












