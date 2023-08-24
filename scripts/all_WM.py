import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from finep_alzheimer.posproc.WM import (
    calc_volume_and_area,
    extract_wm_from_filled_rois,
    fill_rois_sum_mask,
    join_rois,
)
from finep_alzheimer.utils.nifti import save

# import logging

# # Configure the logging system
# logging.basicConfig(
#     format='%(asctime)s %(name)s [%(levelname)s]:\n\t %(message)s',
#     datefmt='%y%m%d-%H:%M:%S,%f',
#     level=logging.DEBUG,
#     filename='project.log',  # Replace with the desired log file path
# )

# # Sample log messages
# logging.info('[Node] Finished "fs_isrunning", elapsed time 0.000809s.')
# logging.warning('Storing result file without outputs')
# logging.warning('[Node] Error on "fmriprep_23_0_wf.single_subject_OAS30899_wf.anat_preproc_wf.fs_isrunning" (/work/fmriprep_23_0_wf/single_subject_OAS30899_wf/anat_preproc_wf/fs_isrunning)')
# logging.error('Node fs_isrunning failed to run on host e46179bcc65a.')
# logging.error('Saving crash info to /out/fmriprep-23.0.2/sub-OAS30899/log/20230524-135020_92c4e90e-3c45-4d3b-be4e-d39a0142e4d0/crash-20230524-135055-root-fs_isrunning-a153d58a-7015-43dd-8c9a-aa38cd13a0e9.txt')
# logging.error('Traceback (most recent call last):\n  File "/opt/conda/lib/python3.9/site-packages/nipype/pipeline/plugins/multiproc.py", line 67, in run_node\n    result["result"] = node.run(updatehash=updatehash)\n  File "/opt/conda/lib/python3.9/site-packages/nipype/pipeline/engine/nodes.py", line 527, in run\n    result = self._run_interface(execute=True)\n  File "/opt/conda/lib/python3.9/site-packages/nipype/pipeline/engine/nodes.py", line 645, in _run_interface\n    return self._run_command(execute)\n  File "/opt/conda/lib/python3.9/site-packages/nipype/pipeline/engine/nodes.py", line 771, in _run_command\n    raise NodeExecutionError(msg)\nnipype.pipeline.engine.nodes.NodeExecutionError: Exception raised while executing Node fs_isrunning.')

# # Close the logging system when done (optional)
# logging.shutdown()

# logging.basicConfig(
#     level=logging.INFO,
#     format=(
#         "%(asctime)s - %(levelname)s - %(filename)s"
#         + " - Line %(lineno)d - %(message)s"
#     ),
#     handlers=[
#         logging.StreamHandler(),
#         logging.FileHandler(
#             os.path.join(root_dir, "processamento_wm.log"), mode="w"
#         ),
#     ],
# )


def process_file(row):
    subject = row["subject"]
    session = row["session"]
    file_list = row["file"]

    filepath = file_list[0].split(os.sep).pop()
    filepath = os.path.join(os.sep, *filepath)

    lt_rois = [roi for roi in file_list if "left" in roi]
    rt_rois = [roi for roi in file_list if "right" in roi]

    # calc left portion
    join, affine = join_rois(rois_files=lt_rois)
    fill = fill_rois_sum_mask(src=join)
    wm = extract_wm_from_filled_rois(img1=fill, img2=join)
    try:
        lt_volume, lt_area = calc_volume_and_area(src=wm)
    except Exception as e:
        lt_volume, lt_area = np.nan, np.nan
        logging.error(str(e))
        with open(os.path.join(root_dir, "error_log_wm.csv"), mode="a") as f:
            f.write(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},Error,{str(e)},{subject},{session},lt_wm\n"
            )

    # calc right portion
    join, affine = join_rois(rois_files=rt_rois)
    fill = fill_rois_sum_mask(src=join)
    wm = extract_wm_from_filled_rois(img1=fill, img2=join)
    try:
        rt_volume, rt_area = calc_volume_and_area(src=wm)
    except Exception as e:
        rt_volume, rt_area = np.nan, np.nan
        logging.error(str(e))
        with open(os.path.join(root_dir, "error_log.csv"), mode="a") as f:
            f.write(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},Error,{str(e)},{subject},{session},rt_wm\n"
            )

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

    return new_row


if __name__ == "__main__":
    root_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/FastSurfer"
    csv_header = [
        "Date Time",
        "Level",
        "Error Message",
        "Subject",
        "Session",
        "Label",
    ]
    with open(os.path.join(root_dir, "error_log_wm.csv"), mode="w") as f:
        f.write(",".join(csv_header) + "\n")

    output_dir = root_dir
    wm_file = os.path.join(output_dir, "wm_statistics.csv")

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

    columns = {
        "subject": [],
        "session": [],
        "lt_wm_vol": [],
        "lt_wm_area": [],
        "rt_wm_vol": [],
        "rt_wm_area": [],
    }

    df_final = pd.DataFrame(columns)

    # Use ThreadPoolExecutor e tqdm para executar em paralelo
    # com barra de progresso
    with ThreadPoolExecutor() as executor, tqdm(
        total=len(grouped_data)
    ) as pbar:
        futures = [
            executor.submit(process_file, row)
            for _, row in grouped_data.iterrows()
        ]
        for future in as_completed(futures):
            try:
                df_final = pd.concat(
                    [df_final, future.result()], ignore_index=True
                )
            except Exception as e:
                logging.error(str(e))
                with open(
                    os.path.join(root_dir, "error_log.csv"), mode="a"
                ) as f:
                    f.write(
                        (
                            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},"
                            + f"Error,{str(e)},{None},{None},rt_wm\n"
                        )
                    )
                continue
            finally:
                pbar.update(1)

    df_final.to_csv(wm_file, index=False)
