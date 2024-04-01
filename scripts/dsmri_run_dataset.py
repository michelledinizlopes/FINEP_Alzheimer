import logging
import os
import subprocess

from finep_alzheimer.utils.utils import regex_path_match


def select_images_to_run(basepath: str, output_base_dir: str):
    all_subdirs = [d for d in os.listdir(basepath)]
    for subdir in all_subdirs:
        command = [
            "python",
            "dsmri.py",
            os.path.join(output_base_dir, subdir),
            os.path.join(basepath, subdir)"
        ]
        subprocess.run(command)

    # python dsmri.py output_folder_name “input directory"


if __name__ == "__main__":
    basepath = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w_conformed"
    )
    output_base_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/dsmri_output"
    )

    select_images_to_run(basepath=basepath, output_base_dir=output_base_dir)
