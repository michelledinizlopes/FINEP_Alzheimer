import nibabel as nib
import numpy as np
import os
import csv

def calculate_white_volume(data):   
    white_volume = np.sum(data)
    white_volume = int(white_volume)
    return white_volume


csv_file_path = '/home/michelle/FINEP/FINEP-Alzheimer/results_csf_wm_gm_44ID_volume.csv'

main_folder = '/home/michelle/FINEP/OUTPUTS/csf_wm_gm_44ID'

results = []

for subject_folder in os.listdir(main_folder):
    try:
        if subject_folder.startswith('sub-OAS'):
            subject_id = subject_folder.replace('sub-', '')  # Extract numerical part
            subject_path = os.path.join(main_folder, subject_folder)
            for session_folder in os.listdir(subject_path):
                if session_folder.startswith('fs_d'):
                    session_id = session_folder.replace('fs_d', '')  # Extract numerical part
                    session_path = os.path.join(subject_path, session_folder)
                    white_mask_path = os.path.join(session_path, 'white_matter.nii.gz')
                    gray_mask_path = os.path.join(session_path, 'white_gray_matter.nii.gz')
                    both_mask_path = os.path.join(session_path, 'gray_matter.nii.gz')
                    csf_path = os.path.join(session_path, 'CSF.nii.gz')

                    masks_gray_matter = nib.load(gray_mask_path).get_fdata()

                    masks_white_matter = nib.load(white_mask_path).get_fdata()

                    all_masks = nib.load(both_mask_path).get_fdata()

                    csf =nib.load(csf_path).get_fdata()

                    gray_matter_volume = calculate_white_volume(masks_gray_matter)

                    white_matter_volume = calculate_white_volume(masks_white_matter)

                    gray_white_matter_volume = calculate_white_volume(all_masks)

                    csf_volume = calculate_white_volume(csf)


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

