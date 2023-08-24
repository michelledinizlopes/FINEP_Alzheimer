import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime

import numpy as np

from finep_alzheimer.posproc.rois import segment_roi
from finep_alzheimer.utils.labels import labels
from finep_alzheimer.utils.nifti import read_nifti_file, save

root_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/FastSurfer"
# root_dir = "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30007 (testes)/fs_d1636"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(root_dir, "processamento.log"), mode="w"
        ),
    ],
)

csv_header = [
    "Date Time",
    "Level",
    "Error Message",
    "Subject",
    "Session",
    "Label",
]
with open("error_log.csv", mode="w") as f:
    f.write(",".join(csv_header) + "\n")


def extract_rois_and_infos(
    src: np.ndarray,
    atlas_dir: str,
    header,
    affine: np.ndarray = None,
    hemispheres: list[str] = ["left", "right"],
    labels: list[str] = ["entorhinal", "Hippocampus", "parahippocampal"],
    subject: str = "",
    session: int = 0,
):
    data = dict()
    for _roi in labels:
        for hemisphere in hemispheres:
            try:
                (
                    roi,
                    verts,
                    faces,
                    normals,
                    values,
                    volume,
                    width,
                    length,
                    height,
                    surface_area,
                ) = segment_roi(src=src, structure=_roi, hemisphere=hemisphere)
                portion_data = {
                    f"{_roi[:3].lower()}_vol_{hemisphere[0]}": volume,
                    f"{_roi[:3].lower()}_area_{hemisphere[0]}": surface_area,
                }
                data.update(portion_data)
                save(
                    src=roi,
                    filename=(_roi + ".nii.gz"),
                    header=header,
                    affine=affine,
                    suffix=hemisphere,
                    filepath=atlas_dir,
                )
            except Exception as e:
                error_msg = str(e)
                logging.error(error_msg)
                with open(
                    os.path.join(root_dir, "error_log.csv"), mode="a"
                ) as f:
                    f.write(
                        (
                            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},"
                            + f"Error,{error_msg},{subject},{session},{_roi}\n"
                        )
                    )
                continue


def process_file(file_data):
    hdr, atlas, affine = read_nifti_file(
        src=file_data["file"], return_affine=True
    )
    lbs = deepcopy(labels)
    for lb in ["entorhinal", "Hippocampus"]:
        lbs.remove(lb)

    extract_rois_and_infos(
        src=atlas,
        atlas_dir=file_data["root"],
        header=hdr,
        labels=lbs,
        subject=file_data["subject"],
        session=file_data["session"],
    )


if __name__ == "__main__":
    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"

    data = []
    for root, dirs, files in os.walk(root_dir):
        for name in files:
            if name == atlas_name:
                cut = root.split(os.sep)[-3:]
                file = os.path.join(root, name)
                subject = cut[0].split("-")[-1]
                session = int(cut[1].split("_")[-1].split("d")[-1])
                data.append(
                    {
                        "subject": subject,
                        "session": session,
                        "file": file,
                        "root": root,
                    }
                )

    # Use ThreadPoolExecutor para executar em paralelo
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(process_file, file_data) for file_data in data
        ]
        for future in as_completed(futures):
            future.result()
