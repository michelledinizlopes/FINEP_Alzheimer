
import nibabel as nib 
import os

main_folder = "/home/michelle/FINEP/OUTPUTS/FINEPrep_OASIS/OASIS3"

for subject_folder in os.listdir(main_folder):

    try:
        if subject_folder.startswith('sub-OAS'):
            subject_path = os.path.join(main_folder, subject_folder)
            for session_folder in os.listdir(subject_path):
                
                if session_folder.startswith('fs_d'):
                    run_id = None
                    session_id = session_folder.replace('fs_d', '')  # Extract numerical part
                    session_path = os.path.join(subject_path, session_folder, 'mri')
                    nifti_path = os.path.join(session_path, 'orig_nu.mgz')
                    orig_path = os.path.join(session_path, 'orig_nu.nii.gz')

                    # Load nifti image
                    nifti_img = nib.load(nifti_path)
                    nib.save(nifti_img, orig_path)



                elif session_folder.startswith('run'):
                    run_id = session_folder

                    session_folder = os.path.join(main_folder, subject_folder, run_id)

                    for day_folder in os.listdir(session_folder):
                        

                        session_path = os.path.join(subject_path, session_folder, day_folder, 'mri')

                        nifti_path = os.path.join(session_path, 'orig_nu.mgz')
                        orig_path = os.path.join(session_path, 'orig_nu.nii.gz')

                        # Load nifti image
                        nifti_img = nib.load(nifti_path)
                        nib.save(nifti_img, orig_path)



    except Exception as e:
        print(f"Error processing image: {e}")
