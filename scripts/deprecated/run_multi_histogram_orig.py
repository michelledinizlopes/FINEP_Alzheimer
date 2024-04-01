import nibabel as nib
import numpy as np
import csv 
import os
import matplotlib.pyplot as plt
from typing import Union
import SimpleITK as sitk
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray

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

main_folder = "/home/michelle/FINEP/OUTPUTS/FINEPrep_OASIS/OASIS3"
csv_file_path = '/home/michelle/FINEP/FINEP-Alzheimer/results_histogram_full_OASIS.csv'
results = []


for subject_folder in os.listdir(main_folder):
    try:
        if subject_folder.startswith('sub-OAS'):
            
            subject_id = subject_folder.replace('sub-', '')  # Extract numerical part
            subject_path = os.path.join(main_folder, subject_folder)
            for session_folder in os.listdir(subject_path):
                
                
                if session_folder.startswith('fs_d'):
                    
                    run_id = None
                    session_id = session_folder.replace('fs_d', '')  # Extract numerical part
                    session_path = os.path.join(subject_path, session_folder, 'mri')
                    nifti_path = os.path.join(session_path, 'orig_nu.nii.gz')

                    #head_path = os.path.join(session_path, 'head_mask.nii.gz')
                    

                    # Load nifti image
                    nifti_img = nib.load(nifti_path)
                    nifti_data = nifti_img.get_fdata()
                    segmented_img, head_mask = background_stripping(nifti_data)

                    #head_mask_nifti = nib.Nifti1Image(head_mask, affine= nifti_img.affine)
                    #nib.save(head_mask_nifti, head_path)

                    masked_image = (head_mask * nifti_data)

                    background = nifti_data - masked_image

                    mri_data_flat = background.flatten()

                    # subject_path_histogram = os.path.join(histograms_folder, subject_folder)

                    # if not os.path.exists(subject_path_histogram):
                    #     os.makedirs(subject_path_histogram)

                    #     histogram_path = os.path.join(subject_path_histogram, session_folder)

                    #     os.makedirs(histogram_path)
                    # else:

                    #     histogram_path = os.path.join(subject_path_histogram, session_folder)

                    #     os.makedirs(histogram_path)

                    # jpg_path = os.path.join(histogram_path, "histograma.jpg")

                    # Create figure and axis objects
                    counts, bins, _ = plt.hist(mri_data_flat, color='blue', alpha=0.7, range=(1, mri_data_flat.max()))

                    # plt.xlabel('Intensity')
                    # plt.ylabel('Frequency')
                    # plt.title(f'Histograma {subject_id}_{session_id}')
                    # plt.grid(True)

                    # plt.savefig(jpg_path, format='jpg')
                    # plt.close()
            
                    max_count_frequency = max(counts)
                    max_count_intensity = max(bins)

                    ok = " "

                    if max_count_frequency > 18000:

                        ok = "ruim"

                    else:

                        ok = "boa"
                        
                    # Append to results list
                    results.append([subject_id, session_id, run_id, ok, max_count_frequency, max_count_intensity])

                elif session_folder.startswith('run'):
                    run_id = session_folder
                    session_folder = os.path.join(main_folder, subject_folder, run_id)

                    for day_folder in os.listdir(session_folder):

                        session_id = day_folder.replace('fs_d', '')  # Extract numerical part
                        session_path = os.path.join(subject_path, session_folder, day_folder, 'mri')

                        nifti_path = os.path.join(session_path, 'orig_nu.nii.gz')

                        # Load nifti image
                        nifti_img = nib.load(nifti_path)
                        nifti_data = nifti_img.get_fdata()
                        segmented_img, head_mask = background_stripping(nifti_data)


                        masked_image = (head_mask * nifti_data)

                        background = nifti_data - masked_image

                        mri_data_flat = background.flatten()


                        # Create figure and axis objects
                        counts, bins, _ = plt.hist(mri_data_flat, color='blue', alpha=0.7, range=(1, mri_data_flat.max()))
                
                        max_count_frequency = max(counts)
                        max_count_intensity = max(bins)

                        ok = " "

                        if max_count_frequency > 18000:

                            ok = "ruim"

                        else:

                            ok = "boa"
                            
                        # Append to results list
                        results.append([subject_id, session_id, run_id, ok, max_count_frequency, max_count_intensity])

 

    except Exception as e:
        print(f"Error processing image: {e}")

# Save to CSV

with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Subject', 'Session', "Run", 'Ruido', "Pico Frequencia", "Pico Intensidade"])
    writer.writerows(results)

print("CSV file created successfully.")
