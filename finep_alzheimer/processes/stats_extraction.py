import csv
import os
from copy import deepcopy

from finep_alzheimer.stats.stats import stats_extractor
from finep_alzheimer.utils.utils import populate_metadata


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

    with open(
        os.path.join(pipeline_settings["OUTPUT_DSESSION_DIR"], FILENAME),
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

    return
