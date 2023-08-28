import logging
import os

import nibabel as nib
import numpy as np
import pandas as pd

from finep_alzheimer.core.logger import logger_call, setup_logger
from finep_alzheimer.posproc.WM import (
    calc_volume_and_area,
    fill_rois_sum_mask,
    join_rois,
)
from finep_alzheimer.posproc.wm_hipocampus_segmentation import (
    extract_wm_from_hpcr,
    gmm_segmentation,
    wm_hpcr_noise_cleanup,
)
from finep_alzheimer.utils import get_paths_and_params_from_subject_file
from finep_alzheimer.utils.nifti import save


@logger_call()
def group_hpcr_files_by_subject_and_session(root_dir: str):
    data = []
    for root, dirs, files in os.walk(root_dir):
        for name in files:
            if any(
                n in name
                for n in ["entorhinal", "Hippocampus", "parahippocampal"]
            ):
                # List all paths and params based on the file name or file path
                # Creates the ['mri', 'rois', 'hpcr'] folders if doesn't exists
                params = get_paths_and_params_from_subject_file(
                    subj_path=os.path.join(root, name),
                    create_subdirs=True,
                )
                data.append(
                    {
                        "subject": params["subj_id"],
                        "session": params["session"],
                        "file": params["subj_path"],
                    }
                )
    df = pd.DataFrame(data=data)
    grouped_data = (
        df.groupby(["subject", "session"])["file"].apply(list).reset_index()
    )
    return grouped_data


@logger_call()
def create_hpcr_files_and_error_report(grouped_data, root_dir):
    columns = {
        "subject": [],
        "session": [],
        "lt_wm_vol": [],
        "lt_wm_area": [],
        "rt_wm_vol": [],
        "rt_wm_area": [],
    }

    df_final = pd.DataFrame(columns)

    for index, row in grouped_data.iterrows():
        subject = row["subject"]
        session = row["session"]
        file_list = row["file"]
        paths_and_params = get_paths_and_params_from_subject_file(
            subj_path=file_list[0]
        )
        mri_dir = paths_and_params["output_mri_dir"]
        hpcr_dir = paths_and_params["output_hpcr_dir"]

        orig_nu = nib.load(os.path.join(mri_dir, "orig_nu.mgz")).get_fdata()

        lt_rois = [roi for roi in file_list if "left" in roi]
        rt_rois = [roi for roi in file_list if "right" in roi]

        lt_volume, lt_area, rt_volume, rt_area = (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

        # calc left and right portions
        for portion in [{"left": lt_rois}, {"right": rt_rois}]:
            hemisphere = str(list(portion.keys())[0])

            try:
                values = list(portion.values())[0]
                if len(values) < 3:
                    raise ValueError(
                        "Some of the files from hippocampus region is missing"
                    )
                join, affine = join_rois(rois_files=values)
                fill = fill_rois_sum_mask(src=join)
                save(
                    src=fill,
                    filename="hpc_region.nii.gz",
                    header=None,
                    affine=affine,
                    suffix=hemisphere,
                    filepath=hpcr_dir,
                )

            except Exception as e:
                print(e)
                continue

            try:
                isolated = orig_nu * fill
                params = gmm_segmentation(src=isolated)
                img, mask = extract_wm_from_hpcr(src=isolated, **params)

                final = wm_hpcr_noise_cleanup(img)

                save(
                    src=final,
                    filename="hpcr_wm_seg.nii.gz",
                    header=None,
                    affine=affine,
                    suffix=hemisphere,
                    filepath=hpcr_dir,
                )
                volume, area = calc_volume_and_area(src=final)
            except Exception as e:
                print(e)

            else:
                if hemisphere == "left":
                    lt_volume, lt_area = volume, area
                else:
                    rt_volume, rt_area = volume, area

        new_row = pd.DataFrame(
            {
                "subject": [subject],
                "session": [session],
                "lt_wm_vol": [lt_volume],
                "lt_wm_area": [lt_area],
                "rt_wm_vol": [rt_volume],
                "rt_wm_area": [rt_area],
            }
        )

        df_final = pd.concat([df_final, new_row], ignore_index=True)

    wm_file = os.path.join(root_dir, "wm_statistics.csv")
    df_final.to_csv(wm_file, index=False)


if __name__ == "__main__":
    root_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/TESTE_WM"
    setup_logger(filename=os.path.join(root_dir, "wm_logger.log"))

    grouped_data = group_hpcr_files_by_subject_and_session(root_dir=root_dir)

    create_hpcr_files_and_error_report(
        grouped_data=grouped_data, root_dir=root_dir
    )
    logging.INFO("Process done")
