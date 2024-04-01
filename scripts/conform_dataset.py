import logging
import os

import nibabel as nib
from nibabel.processing import conform

from finep_alzheimer.utils.utils import normalize_0_255_uint8, regex_path_match


def setup_logger(filename=None):
    logging.basicConfig(
        format="[%(asctime)s %(name)s %(levelname)s]: %(message)s",
        datefmt="%y/%m/%d-%H:%M:%S",
        level=logging.DEBUG,
        filename=filename,
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "[%(asctime)s %(name)s %(levelname)s]: %(message)s"
    )
    console_handler.setFormatter(formatter)
    logging.getLogger("").addHandler(console_handler)


def norm_image(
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


def select_images_to_norm(basepath: str, output_base_dir: str):
    for root, dirs, files in os.walk(basepath):
        for file in files:
            if file.endswith(".nii.gz"):
                filepath = os.path.join(root, file)
                subject_id, session, run_number = regex_path_match(filepath)

                if run_number is None or run_number == 1:
                    norm_image(
                        filepath=filepath, filename=file, subject_id=subject_id
                    )


if __name__ == "__main__":
    basepath = "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w"
    output_base_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w_conformed"
    )
    setup_logger(os.path.join(output_base_dir, "output.log"))
    select_images_to_norm(basepath=basepath, output_base_dir=output_base_dir)
