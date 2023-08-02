import os
import csv

import pandas as pd

from finep_alzheimer.fineprep import FINEPrep
from finep_alzheimer.utils.utils import get_project_root

files_path = []
root_dir = "/home/michelle/FINEP/DATASETS/ID44_T1w"
output_dir = "/home/michelle/FINEP/OUTPUTS"


error_fields = ["MR ID", "error_log"]
error_file = os.path.join(output_dir, "error_dataset.csv")

dataset_file = os.path.join(output_dir, "statistics_dataset.csv")

if not os.path.exists(error_file):
    error_df = pd.DataFrame(columns=error_fields)
    error_df.to_csv(error_file, index=False)
    del error_df

for root, dirs, files in os.walk(root_dir, topdown=True):
    for name in files:
        if "run" in name and "run-01" not in name:
            continue
        files_path.append(os.path.join(root, name))


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(get_project_root(), "OASIS3_DATA.csv"))
    ids = df["MR ID"].to_list()
    for file in files_path:
        filename = file.split("/")[-1]
        subj_id, session = filename.split("_")[0], filename.split("_")[1]
        subj_id = subj_id.split("-")[-1]
        session = session.split("-")[-1]
        ses = int(session.split("d")[-1])

        sub = f"{subj_id}_MR_{session}"
        if sub in ids:
            try:
                error_df = pd.read_csv(error_file)
                errors = error_df["MR ID"].to_list()
                if sub in errors:
                    continue
                
                processed_df = pd.read_csv(dataset_file)
                proc_data = processed_df[["subject", "session"]].to_dict("split")
                procd = proc_data["data"]

                if [f"{subj_id}", ses] in procd:
                    continue

                prep = FINEPrep(subject=file, output_dir=output_dir)

                prep.run()
            except Exception as e:
                with open(error_file, "a") as err_file:
                    data = {"MR ID": sub, "error_log": str(e)}
                    row_writer = csv.DictWriter(
                        err_file, fieldnames=error_fields
                    )
                    row_writer.writerow(data)
        else:
            error_df = pd.read_csv(error_file)
            errors = error_df["MR ID"].to_list()
            if sub in errors:
                continue

            print("Not Found")
            with open(error_file, "a") as err_file:
                data = {"MR ID": sub, "error_log": "Skipped"}
                row_writer = csv.DictWriter(
                    err_file,
                    fieldnames=error_fields
                )
                row_writer.writerow(data)
