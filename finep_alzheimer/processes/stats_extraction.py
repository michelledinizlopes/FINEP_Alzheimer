import csv
import os
from copy import deepcopy

import pandas as pd

from finep_alzheimer.stats.stats import stats_extractor
from finep_alzheimer.utils.utils import (
    extract_fastsurfer_stats_strcutures_data,
    populate_metadata,
)


def call_stats_extraction(engine: object, ENABLED: bool, FILENAME: bool):
    def header_check(header):
        try:
            zooms = header.get_zooms()
        except Exception as e:
            print(e)
            return None
        else:
            return zooms

    if ENABLED is False:
        return

    pipeline_settings = deepcopy(engine.pipeline_settings)
    header = deepcopy(engine.raw_header)
    voxels = header_check(header)

    metadata = [
        "# Segmentation Statistics",
        f"# Subject = {pipeline_settings['SUBJ_ID']}",
        f"# Session = {pipeline_settings['SESSION']}",
        "# Biological_Sex = None",
        "# Laterality = None",
        "# Educational_Level = None",
        "# Race = None",
        "# Age = None",
        "# Magnetic_Field_Strength = None",
        f"# Voxel = {voxels}",
        f"# Voxel_Size = {(voxels[0])*(voxels[1])*(voxels[2]) if voxels else None}",
        f"# Slice_Thickness = {voxels[-1] if voxels else None}",
        "# Sequence_Variant = None",
        "# Scan_Category = None",
        "# Echotime = None",
        "# Repetition_Time = None",
        "# Phase_Encoding = None",
    ]

    csv_header = [
        "NVoxels",
        "Hemisphere",
        "SurfaceArea",
        "StructName",
    ]

    metadata = populate_metadata(metadata=metadata, settings=pipeline_settings)
    stats_tsv_path = os.path.join(
        pipeline_settings["OUTPUT_DSESSION_DIR"], FILENAME
    )
    with open(
        stats_tsv_path,
        mode="w",
    ) as file:
        for line in metadata:
            file.write(line + "\n")

        writer = csv.writer(file, delimiter="\t")
        writer.writerow(csv_header)

        dict_writer = csv.DictWriter(
            file, fieldnames=csv_header, delimiter="\t"
        )
        stats_extractor(
            root_dirs=[
                pipeline_settings["OUTPUT_ROIS_DIR"],
                pipeline_settings["OUTPUT_HPCR_DIR"],
            ],
            dict_writer=dict_writer,
        )

    # Generate csv with all rois and subject info
    subj_data = {
        "Subject": pipeline_settings["SUBJ_ID"],
        "Session": pipeline_settings["SESSION"],
        "Run": pipeline_settings["RUN"],
        "Age": pipeline_settings["AGE"],
        "GENDER": pipeline_settings["GENDER"],
    }

    fs_stats_filename = "aseg+DKT.stats"
    fs_data = extract_fastsurfer_stats_strcutures_data(
        os.path.join(
            pipeline_settings["OUTPUT_STATS_DIR"],
            fs_stats_filename,
        )
    )
    if not fs_data:
        raise ValueError("Fast Surfer was not able to generate ROI's stats.")

    df = pd.read_csv(stats_tsv_path, sep="\t", skiprows=17)

    # Modify StructName to include Hemisphere
    df["StructName"] = df["Hemisphere"] + "_" + df["StructName"]

    # Group by the modified "StructName" and aggregate the values
    grouped = df.groupby("StructName").sum()["NVoxels"]

    # Transform to dictionary
    grouped_dict = grouped.to_dict()

    pipe_data = {
        "hpcr_wm_right": grouped_dict.get("right_hpcr_wm", 0),
        "hpcr_wm_left": grouped_dict.get("left_hpcr_wm", 0),
        "Right_choroid_volume": grouped_dict.get("right_choroid-fissure", 0),
        "Left_choroid_volume": grouped_dict.get("left_choroid-fissure", 0),
        "Right_eye_volume": grouped_dict.get("right_eye", 0),
        "Left_eye_volume": grouped_dict.get("left_eye", 0),
    }

    subj_data.update(fs_data)
    subj_data.update(pipe_data)

    response = pd.DataFrame(data=[subj_data])

    stats_csv_path = os.path.join(
        pipeline_settings["OUTPUT_DSESSION_DIR"], "full_stats.csv"
    )
    response.to_csv(stats_csv_path, index=False)

    return response
