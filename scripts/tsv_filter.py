import os

import pandas as pd

root_dir = (
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/FINEprep-sub-OAS30007"
)

for root, dirs, files in os.walk(root_dir):
    for file in files:
        if file != "stats.tsv":
            continue

        filepath = os.path.join(root, file)

        metadata = []
        with open(filepath, "r") as f:
            cnt = 0
            while True:
                if cnt > 20:
                    break

                current_line = f.readline()
                if current_line.lower().startswith("nvoxels"):
                    break

                metadata.append(current_line)
                cnt += 1

        subject, session = metadata[1:3]
        skip_rows = range(len(metadata) + 1)

        df = pd.read_csv(filepath, sep="\t", skiprows=skip_rows)
