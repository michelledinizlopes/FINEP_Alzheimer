import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np

from finep_alzheimer.utils.utils import get_paths_and_params_from_subject_file


def conform_image(
    image_path, file_name, output_dir, target_shape=(256, 256, 256)
):
    # params = get_paths_and_params_from_subject_file(
    #     subj_path=image_path, output_dir=output_dir, create_subdirs=False
    # )
    # print(params["FILENAME"])
    # Load the image
    img = nib.load(image_path)
    data = img.get_fdata()

    # Determine how much padding is needed in each dimension
    pad_width = []
    for s, t in zip(data.shape, target_shape):
        before = max(0, (t - s) // 2)
        after = max(0, t - s - before)
        pad_width.append((before, after))

    # Pad the image with zeros
    padded_data = np.pad(data, pad_width, mode="constant")

    # Create a new Nifti image with the padded and conformed data
    conformed_img = nib.Nifti1Image(padded_data, img.affine, img.header)
    os.makedirs(output_dir, exist_ok=True)
    output = os.path.join(output_dir, file_name)
    print(output)
    nib.save(
        conformed_img,
        output,
    )


root_dir = "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w"
output_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/Conformed"

data = []
for root, dirs, files in os.walk(root_dir):
    for file in files:
        if file.endswith(".nii.gz"):
            data.append(os.path.join(root, file))

if __name__ == "__main__":
    # with ThreadPoolExecutor() as executor:
    #     futures = [
    #         executor.submit(conform_image, file_data, output_dir=output_dir)
    #         for file_data in data
    #     ]
    #     for future in as_completed(futures):
    #         future.result()
    conform_image(
        image_path="/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/flanker_dataset/sub-25/anat/sub-25_T1w.nii.gz",
        file_name="sub-25_T1w.nii.gz",
        output_dir="/home/andre/gitworkspace",
    )
