import asyncio
import csv
import os
from copy import deepcopy
from typing import Union

from finep_alzheimer.posproc.choroid_fissure import choroid_fissure_extractor
from finep_alzheimer.posproc.hpcr_image_extraction import hpcr_image_extractor
from finep_alzheimer.posproc.hpcr_mask_extraction import hpcr_mask_extractor
from finep_alzheimer.posproc.hpcr_wm_extraction import hpcr_wm_extractor
from finep_alzheimer.posproc.rois import multi_rois_extractor
from finep_alzheimer.preproc import (
    background_stripping,
    bias_field_correction,
    denoise_method,
    run_fastsurfer,
)
from finep_alzheimer.stats.stats import stats_extractor
from finep_alzheimer.utils import add_suffix_to_filename, get_project_root
from finep_alzheimer.utils.nifti import read_nifti_file, save, save_async
from finep_alzheimer.utils.posproc import cast_func, read_stored_or_files
from finep_alzheimer.utils.utils import populate_metadata


def call_background_stripping(
    engine: object,
    ENABLED: bool,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_background_stripping.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored
    stored = background_stripping(src=stored[0])
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_background_stripping.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for data, suffix in zip(stored, ["NoBackground", "HeadMask"]):
            asyncio.run(
                save_async(
                    src=data,
                    filename=pipeline_settings["FILENAME"],
                    header=None,
                    affine=engine.raw_affine,
                    suffix=suffix,
                    filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
                )
            )
    return stored


def call_n4_bias_field_correction(
    engine: object,
    ENABLED: bool,
    ITERATIONS: int,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            stored = cast_func(
                stored=stored,
                name=call_n4_bias_field_correction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
        return stored
    head_mask = stored[1]
    stored = stored[0]
    for _ in range(int(ITERATIONS)):
        stored = bias_field_correction(
            src=stored, head_mask=head_mask, shrinkFactor=4
        )

    if CAST:
        stored = cast_func(
            stored=stored,
            name=call_n4_bias_field_correction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
    if SAVE:
        asyncio.run(
            save_async(
                src=stored[0],
                filename=pipeline_settings["FILENAME"],
                header=None,
                affine=engine.raw_affine,
                suffix="N4BiasFieldCorrection",
                filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
            )
        )
    return stored


def call_denoise_method(
    engine: object,
    ENABLED: bool,
    METHOD: str,
    PARAMS: dict,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_denoise_method.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored
    stored = denoise_method(src=stored, METHOD=METHOD, **PARAMS)
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_denoise_method.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        save(
            src=stored,
            filename=pipeline_settings["FILENAME"],
            header=None,
            affine=engine.raw_affine,
            suffix="denoise",
            filepath=pipeline_settings["OUTPUT_PREPROC_DIR"],
        )
    return stored


def call_fastsurfer(
    engine: object,
    ENABLED: bool,
    DEVICE: str,
    FREESURFER_LICENSE: dict,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED:
        FILENAME = pipeline_settings["FILENAME"]
        OUTPUT_PREPROC_DIR = pipeline_settings["OUTPUT_PREPROC_DIR"]
        OUTPUT_SUBJ_DIR = pipeline_settings["OUTPUT_SUBJ_DIR"]
        DSESSION = pipeline_settings["DSESSION"]
        if DEVICE == "gpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer_gpu.sh"
            )

        elif DEVICE == "cpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer.sh"
            )
        run_fastsurfer(
            fastsurfer_script_path=fastsurfer_script_path,
            subject_dir=OUTPUT_PREPROC_DIR,
            output_dir=OUTPUT_SUBJ_DIR,
            t1w_file=add_suffix_to_filename(FILENAME, "denoise"),
            derivatives_dir=f"fs_{DSESSION}",
            fs_license_dir=get_project_root(),
            fs_license_name="FreeSurfer_license.txt",
        )

    img_name = "orig_nu.mgz"
    img_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], img_name)
    hdr, img, affine = read_nifti_file(
        src=img_path,
        return_affine=True,
    )

    engine.affine = affine
    stored = img

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_fastsurfer.__name__,
            CAST=CAST,
            SAVE=False,
        )
        stored = result
    return stored


def call_choroidal_rois_extraction(
    engine: object,
    ENABLED: bool,
    HEMISPHERE: Union[str, list],
    THRESHOLD: Union[str, float, tuple, list],
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_choroidal_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    atlas_path = os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], atlas_name)
    hdr, atlas, affine = read_nifti_file(
        src=atlas_path,
        return_affine=True,
    )

    threshold = THRESHOLD
    hemisphere = HEMISPHERE

    if isinstance(threshold, str):
        threshold = [float(threshold)]

    if isinstance(hemisphere, str):
        hemisphere = [hemisphere]
        if len(threshold) > 1:
            raise ValueError(
                "Only one hemisphere was inputed with two or more thresholds"
            )

    stored = choroid_fissure_extractor(
        src=stored,
        atlas=atlas,
        threshold=threshold,
        hemisphere=hemisphere,
        model_base_path=pipeline_settings["MODELS_BASE_DIR"],
    )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_choroidal_rois_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result

    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_ROIS_DIR"],
                )
            )

    return stored


def call_rois_extraction(
    engine: object,
    ENABLED: bool,
    ROIS: Union[str, list],
    HEMISPHERE: Union[str, list],
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
    hdr, atlas, affine = read_nifti_file(
        src=os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], atlas_name),
        return_affine=True,
    )

    engine.affine, engine.header = affine, hdr

    stored = multi_rois_extractor(
        atlas=atlas, structure=ROIS, hemisphere=HEMISPHERE
    )
    if CAST:
        result = cast_func(
            stored=stored,
            name=call_rois_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result

    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_ROIS_DIR"],
                )
            )

    return stored


def call_hpcr_mask_extraction(
    engine: object,
    ENABLED: bool,
    ITERATIONS: int,
    KERNELRADIUS: int,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    # Gets rois from stored param, this data needs to be a RoiStructure object
    try:
        data = {"left": [], "right": [], "both": []}
        for _roi in stored:
            if any(
                n in _roi.structure
                for n in ["entorhinal", "Hippocampus", "parahippocampal"]
            ):
                if _roi.hemisphere == "left":
                    data["left"].append(_roi.data)
                elif _roi.hemisphere == "right":
                    data["right"].append(_roi.data)
                else:
                    data["both"].append(_roi.data)

    # Gets rois from saved files into rois directory
    except Exception:
        data = {"left": [], "right": [], "both": []}
        try:
            for root, _, files in os.walk(
                pipeline_settings["OUTPUT_ROIS_DIR"]
            ):
                for name in files:
                    if any(
                        n in name
                        for n in [
                            "entorhinal",
                            "Hippocampus",
                            "parahippocampal",
                        ]
                    ):
                        if "left" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["left"].append(_roi)
                        elif "left" in name:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["right"].append(_roi)
                        else:
                            _, _roi = read_nifti_file(
                                src=os.path.join(root, name)
                            )
                            data["both"].append(_roi)
        except Exception:
            raise FileNotFoundError(
                "No Rois files found at "
                f"{pipeline_settings['OUTPUT_ROIS_DIR']}"
            )
    finally:
        stored = hpcr_mask_extractor(
            rois=data, iterations=ITERATIONS, kernel_radius=KERNELRADIUS
        )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_rois_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_HPCR_DIR"],
                )
            )
    return stored


def call_hpcr_image_extraction(
    engine: object,
    ENABLED: bool,
    SAVE: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    data = read_stored_or_files(
        stored=stored,
        target_files="mask",
        target_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
    )
    _, orig = read_nifti_file(
        src=os.path.join(pipeline_settings["OUTPUT_MRI_DIR"], "orig_nu.mgz")
    )
    stored = hpcr_image_extractor(src=orig, masks=data)

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_rois_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_HPCR_DIR"],
                )
            )
    return stored


def call_hpcr_wm_extraction(
    engine: object,
    ENABLED: bool,
    SAVE: bool,
    SAVE_HISTOGRAM: bool,
    CAST: Union[None, callable],
):
    stored = deepcopy(engine.stored_result)
    pipeline_settings = deepcopy(engine.pipeline_settings)

    if ENABLED is False:
        if CAST:
            result = cast_func(
                stored=stored,
                name=call_rois_extraction.__name__,
                CAST=CAST,
                SAVE=SAVE,
            )
            stored = result
        return stored

    data = read_stored_or_files(
        stored=stored,
        target_files="image",
        target_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
    )

    stored = hpcr_wm_extractor(
        src=data,
        save_hist=SAVE_HISTOGRAM,
        output_dir=pipeline_settings["OUTPUT_HPCR_DIR"],
    )

    if CAST:
        result = cast_func(
            stored=stored,
            name=call_rois_extraction.__name__,
            CAST=CAST,
            SAVE=SAVE,
        )
        stored = result
    if SAVE:
        for roi in stored:
            asyncio.run(
                save_async(
                    src=roi.data,
                    filename=(roi.structure + ".nii.gz"),
                    header=engine.header,
                    affine=engine.affine,
                    suffix=roi.hemisphere,
                    filepath=pipeline_settings["OUTPUT_HPCR_DIR"],
                )
            )
    return stored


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
