import os

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from skimage import measure

from finep_alzheimer.core.logger import logger_call, setup_logger
from finep_alzheimer.utils.nifti import save
from finep_alzheimer.utils.utils import ndarray_to_sitk, sitk_to_ndarray


@logger_call()
def join_rois(rois_files: list[str]) -> np.ndarray:
    rois_data = []
    affine = None
    for i, roi in enumerate(rois_files):
        img = nib.load(roi)
        if i == 0:
            affine = img.affine
        rois_data.append(img.get_fdata())

    rois_sum = sum(rois_data)
    return rois_sum, affine


@logger_call()
def fill_rois_sum_mask(src: np.ndarray) -> np.ndarray:
    _, img = ndarray_to_sitk(src=src, dtype=sitk.sitkUInt8)
    closing = sitk.BinaryMorphologicalClosing(
        image1=img, kernelRadius=(3, 3, 3)
    )
    closed = sitk_to_ndarray(src=closing)
    return closed


@logger_call()
def calc_volume_and_area(src: np.ndarray):
    volume = np.sum(src) * np.prod((1, 1, 1))
    surface_area = np.nan
    try:
        verts, faces, normals, values = measure.marching_cubes(
            volume=src, level=0, spacing=(1, 1, 1)
        )
        surface_area = measure.mesh_surface_area(verts, faces)
    except Exception as e:
        print(e)

    return volume, surface_area


if __name__ == "__main__":
    setup_logger(filename="logger.log")
    root_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/"
        "notebooks/data/output/sub-OAS30007/fs_d0061/mri"
    )

    # root_dir = (
    #     "/home/andre/gitworkspace/ENACOM/FINEP/"
    #     + "finep_alzheimer/notebooks/data/output"
    # )
    output_dir = root_dir
    # wm_file = os.path.join(output_dir, "wm_statistics.csv")

    data = []
    for root, dirs, files in os.walk(root_dir):
        for name in files:
            if any(
                n in name
                for n in ["entorhinal", "Hippocampus", "parahippocampal"]
            ):
                cut = root.split(os.sep)[-3:]
                file = os.path.join(root, name)
                subject = cut[0].split("-")[-1]
                session = int(cut[1].split("_")[-1].split("d")[-1])
                data.append(
                    {"subject": subject, "session": session, "file": file}
                )
    df = pd.DataFrame(data=data)
    grouped_data = (
        df.groupby(["subject", "session"])["file"].apply(list).reset_index()
    )

    # columns = {
    #     "subject": [],
    #     "session": [],
    #     "lt_wm_vol": [],
    #     "lt_wm_area": [],
    #     "rt_wm_vol": [],
    #     "rt_wm_area": [],
    # }

    # df_final = pd.DataFrame(columns)

    if not os.path.exists(os.path.join(root_dir, "hpcr")):
        os.makedirs(os.path.join(root_dir, "hpcr"), exist_ok=True)

    for index, row in grouped_data.iterrows():
        subject = row["subject"]
        session = row["session"]
        file_list = row["file"]

        lt_rois = [roi for roi in file_list if "left" in roi]
        rt_rois = [roi for roi in file_list if "right" in roi]

        # calc left and right portions
        for portion in [{"left": lt_rois}, {"right": rt_rois}]:
            join, affine = join_rois(rois_files=list(portion.values())[0])
            fill = fill_rois_sum_mask(src=join)
            try:
                lt_volume, lt_area = calc_volume_and_area(src=fill)
                save(
                    src=fill,
                    filename="hpc_region.nii.gz",
                    header=None,
                    affine=affine,
                    suffix=str(list(portion.keys())[0]),
                    filepath=os.path.join(output_dir, "hpcr"),
                )

            except Exception as e:
                print(e)
                lt_volume, lt_area = np.nan, np.nan

    #     new_row = pd.DataFrame(
    #         {
    #             "subject": [subject],
    #             "session": [session],
    #             "lt_wm_vol": [lt_volume],
    #             "lt_wm_area": [lt_area],
    #             "rt_wm_vol": [rt_volume],
    #             "rt_wm_area": [rt_area],
    #         }
    #     )

    #     df_final = pd.concat([df_final, new_row], ignore_index=True)

    # df_final.to_csv(wm_file, index=False)
