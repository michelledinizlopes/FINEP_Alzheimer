import csv
import os

import pandas as pd

from finep_alzheimer.core.logger import logger_call, setup_logger
from finep_alzheimer.posproc.WM import calc_volume_and_area
from finep_alzheimer.utils import get_paths_and_params_from_subject_file
from finep_alzheimer.utils.nifti import read_nifti_file

csv_header = [
    "subject",
    "session",
    "lt_para_vol",
    "lt_para_area",
    "rt_para_vol",
    "rt_para_area",
]

if __name__ == "__main__":
    root_dir = ""
    csv_file_path = os.path.join(root_dir, "parahippocampal_stats.csv")
    if not os.path.exists(csv_file_path):
        csv_dataset = pd.DataFrame(columns=csv_header)
        csv_dataset.to_csv(csv_file_path, index=False)
        del csv_dataset

    for root, dirs, files in os.walk(
        root_dir,
    ):
        for file in files:
            if "parahippocampal" in file:
                try:
                    data = None
                    params = get_paths_and_params_from_subject_file(
                        os.path.join(root, file)
                    )
                    sub, session = params["subj_id"], int(params["session"])
                    lt_vol, lt_area, rt_vol, rt_area = None, None, None, None
                    if "left" in file:
                        _, img = read_nifti_file(src=os.path.join(root, file))
                        lt_vol, lt_area = calc_volume_and_area(src=img)
                    else:
                        _, img = read_nifti_file(src=os.path.join(root, file))
                        rt_vol, rt_area = calc_volume_and_area(src=img)
                    with open(csv_file_path, "a") as csv_file:
                        data = {
                            "subject": sub,
                            "session": session,
                            "lt_para_vol": lt_vol,
                            "lt_para_area": lt_area,
                            "rt_para_vol": rt_vol,
                            "rt_para_area": rt_area,
                        }
                        row_writer = csv.DictWriter(
                            csv_file, fieldnames=csv_header
                        )
                        row_writer.writerow(data)
                except Exception as e:
                    print(e)
