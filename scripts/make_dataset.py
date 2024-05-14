import csv
import os

import pandas as pd


def eval_value(input_string):
    try:
        result = eval(input_string)
        return result
    except Exception as e:
        print(e)
        return input_string.replace("\n", "")


def extract_hpcr_nvoxels_by_id_and_session(filepath: str):
    data = {}
    skip_rows = 1
    with open(filepath, mode="r") as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith("#") and "=" in line:
                key, value = (
                    line.replace("# ", "").replace("/n", "").split(" = ")
                )
                if key in [
                    "Subject",
                    "Session",
                    "Age",
                    "Biological_Sex",
                    "Race",
                    "Laterality",
                ]:
                    data[key] = eval_value(value)
                skip_rows += 1
    if data:
        df = pd.read_csv(filepath, sep="\t", skiprows=skip_rows)

        # Extract relevant information and update data
        relevant_rows = df[df["StructName"].isin(["hpcr_wm", "hpcr_mask"])]
        for _, row in relevant_rows.iterrows():
            new_key = f"{row['StructName']}_{row['Hemisphere'].lower()}"
            data[new_key] = row["NVoxels"]

        return data

    return {}


def extract_fs_strcutures_nvoxels_by_id_and_session(filepath: str):
    # Initialize an empty dictionary to store the extracted information
    region_dict = {}
    # Open and read the stats file
    with open(filepath, "r") as file:
        struct_name_index = None
        for line in file:
            # Skip lines until the line starting with "ColHeaders"
            if struct_name_index is None:
                if "ColHeaders" not in line:
                    continue
                else:
                    # Read the column headers
                    col_headers = line.strip().split()[2:]
                    # Find the index of the "StructName" column
                    struct_name_index = col_headers.index("StructName")
                    continue

            # Read the data lines and populate the dictionary
            values = line.strip().split()
            region_name = values[struct_name_index]
            nvoxels = int(values[2])  # NVoxels column
            region_dict[region_name] = nvoxels

    if region_dict:
        return region_dict

    return {}


def run(basepath: str, output_file: str):
    data = []
    with open(output_file, mode="a", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        for root, dirs, files in os.walk(basepath):
            for file in files:
                if file == "stats.tsv":
                    path = os.path.join(root, file)
                    try:
                        str_meta = extract_hpcr_nvoxels_by_id_and_session(path)
                        str_meta.update(
                            extract_fs_strcutures_nvoxels_by_id_and_session(
                                os.path.join(root, "stats/aseg+DKT.stats")
                            )
                        )
                        data.append(str_meta)
                    except Exception as e:
                        error = str(e)
                        # Write to CSV
                        csv_writer.writerow([path, error])
    return data


if __name__ == "__main__":
    basepath = "/home/andre/gitworkspace/ENACOM/FINEP/ALZHEIMER/FINEP-Alzheimer/notebooks/data/teste_dsmri_3/sub-OAS30007/old_2_fs_d3807/stats"
    outputdir = "/home/andre/gitworkspace/ENACOM/FINEP/ALZHEIMER/FINEP-Alzheimer/notebooks/data/teste_dsmri_3/sub-OAS30007/old_2_fs_d3807/stats"
    csv_file_path = os.path.join(outputdir, "errors.csv")

    # # Create CSV file if not exists
    # if os.path.exists(csv_file_path) is False:
    #     with open(csv_file_path, mode="w", newline="") as csv_file:
    #         csv_writer = csv.writer(csv_file)
    #         csv_writer.writerow(["path", "error"])

    # data = run(basepath=basepath, output_file=csv_file_path)

    # df = pd.DataFrame(data)
    extract_fs_strcutures_nvoxels_by_id_and_session(
        filepath=os.path.join(basepath, "aseg+DKT.stats")
    )
    # df.to_csv("")
