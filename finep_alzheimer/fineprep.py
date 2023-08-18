import os
import subprocess
from typing import Literal

import numpy as np

from finep_alzheimer.config import load_config
from finep_alzheimer.engine import Engine
from finep_alzheimer.posproc.rois import save_statistics, segment_roi
from finep_alzheimer.preproc.background_stripping import background_stripping
from finep_alzheimer.preproc.bias_correction import bias_field_correction
from finep_alzheimer.preproc.denoise import denoise_method
from finep_alzheimer.processes import (
    call_background_stripping,
    call_denoise_method,
    call_fastsurfer,
    call_hpcr_image_extraction,
    call_hpcr_mask_extraction,
    call_hpcr_wm_extraction,
    call_n4_bias_field_correction,
    call_rois_extraction,
    call_stats_extraction,
)
from finep_alzheimer.utils import (
    get_paths_and_params_from_subject_file as get_params,
)
from finep_alzheimer.utils.labels import labels
from finep_alzheimer.utils.nifti import mgz2nii, read_nifti_file, save
from finep_alzheimer.utils.utils import (
    get_match_csv_line,
    get_project_root,
    get_subject,
)


class FINEPrep:
    """
    FINEPrep is a class that provides functionalities for preprocessing and running the FINEPrep pipeline.

    Parameters
    ----------
    subject : str
        The path to the subject's data.
    output_dir : str, optional
        The output path for storing the preprocessed images and results.

    Attributes
    ----------
    subject : str
        The path to the subject's data.
    output_dir : str
        The output path for storing the preprocessed images and results.
    """

    def __init__(
        self,
        subject: str,
        output_dir: str = "",
        settings_file: str = "",
        device_type: Literal["cpu", "gpu"] = "cpu",
    ) -> None:
        self.subject = subject
        self.output_dir = output_dir
        self.device_type = device_type
        self.config = load_config(settings_file)
        self.config["pipeline"].update(
            get_params(
                subj_path=self.subject,
                output_dir=self.output_dir,
                create_subdirs=True,
            )
        )

    def load_image(self, subject_path):
        header, img, affine = read_nifti_file(
            src=subject_path, return_affine=True
        )
        mask = np.zeros_like(img)
        return header, img, affine, mask

    def preprocess_image(
        self,
        subj: str,
        method: str = "tv",
        params: dict = {"weight": 3, "channel_axis": -1},
    ) -> None:
        """
        Preprocesses the input image by applying background stripping,
        bias field correction, and denoising.

        Parameters
        ----------
        subj : str
            The path to the input image.
        method : str, optional
            The denoising method to use. Defaults to "tv".
        params : dict, optional
            Additional parameters for the denoising method. Defaults to {"weight": 3, "channel_axis": -1}.
        """
        self.header, self.raw, self.affine = read_nifti_file(
            src=subj, return_affine=True
        )
        self.no_bg, self.head_mask = background_stripping(src=self.raw)
        self.bias = bias_field_correction(
            src=self.no_bg, head_mask=self.head_mask
        )
        self.denoised = denoise_method(src=self.bias, method=method, **params)

        self.filename = self.subject.split("/")[-1]
        self.subject_id = self.filename.split("_")[0]

        if self.output_dir == "":
            if self.subject.startswith(str(os.sep)):
                base_path = os.path.join(
                    os.sep, *self.subject.split(str(os.sep))[:-1]
                )
                self.output_path = base_path
            else:
                base_path = os.path.join(*self.subject.split(str(os.sep))[:-1])
                self.output_path = base_path
        else:
            self.output_path = os.path.join(self.output_dir, self.subject_id)

    def save_preprocessed_images(self, images: list[dict]) -> list[str]:
        """
        Saves the preprocessed images to the output path.

        Parameters
        ----------
        images : list[dict]
            The list of preprocessed images as dictionaries with keys "image" and "suffix".

        Returns
        -------
        list[str]
            The list of paths to the saved preprocessed images.
        """
        paths = []
        for image in images:
            img, suffix = image["image"], image["suffix"]
            prep_subj = save(
                src=img,
                filename=self.filename,
                header=self.header,
                affine=self.affine,
                suffix=suffix,
                filepath=self.output_path,
            )
            paths.append(prep_subj)
        return paths

    @staticmethod
    def convert_mgz_to_nii(
        output_dir, subject_id, session=None, replace: bool = False
    ):
        """
        Converts the MGZ files to NIfTI format.

        Parameters
        ----------
        output_dir : str
            The output directory.
        subject_id : str
            The subject ID.
        replace : bool, optional
            If set as True will remove the original mgz files. Defaults to False.
        """
        mri_dir = os.path.join(output_dir, subject_id, "mri")
        with os.scandir(mri_dir) as scan:
            for i in scan:
                if i.is_file() and i.name.endswith(".mgz"):
                    mgz2nii(
                        mgz_path=i.path,
                        output_path=i.path.split(f"/{i.name}")[0],
                    )
                    if replace:
                        os.remove(i.path)

    @staticmethod
    def run_fastsurfer(
        fastsurfer_script_path,
        subject_dir,
        output_dir,
        t1w_file,
        derivatives_dir,
        fs_license_dir,
        fs_license_name: str = "license.txt",
    ):
        """
        Runs the FastSurfer pipeline.

        Parameters
        ----------
        fastsurfer_script_path : str
            The path to the FastSurfer script.
        subject_dir : str
            The subject directory.
        output_dir : str
            The output directory.
        t1w_file : str
            The T1-weighted image file.
        derivatives_dir : str
            The derivatives directory.
        fs_license_dir : str
            The FreeSurfer license directory.
        fs_license_name : str, optional
            The FreeSurfer license name. Defaults to "license.txt".
        """
        command = [
            "bash",
            fastsurfer_script_path,
            "--subject_dir",
            subject_dir,
            "--output_dir",
            output_dir,
            "--fs_license_dir",
            fs_license_dir,
            "--fs_license_name",
            fs_license_name,
            "--t1w_file",
            t1w_file,
            "--subject_id",
            derivatives_dir,
        ]
        subprocess.run(command)

    def run(self):
        """
        Runs the FINEPrep pipeline.
        """
        self.preprocess_image(subj=self.subject)
        images = [
            {"image": self.head_mask, "suffix": "HeadMask"},
            {"image": self.no_bg, "suffix": "NoBackground"},
            {"image": self.bias, "suffix": "BiasFieldCorrected"},
            {"image": self.denoised, "suffix": "Denoised"},
        ]
        paths = self.save_preprocessed_images(images)

        splittedpath = paths[-1].split("/")
        filename = splittedpath.pop()
        session = filename.split("_")[1]
        session = session.split("-")[-1]
        derivatives = "fs_" + str(session)
        filepath = os.path.join(os.sep, *splittedpath)

        if self.device_type == "gpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer_gpu.sh"
            )

        elif self.device_type == "cpu":
            fastsurfer_script_path = os.path.join(
                get_project_root(), "./fastsurfer.sh"
            )

        else:
            raise ValueError(
                "device_type parameter must be one of ['cpu', 'gpu']"
            )

        if os.path.exists("FreeSurfer_license.txt"):
            fs_license_dir = "./"
            print(fs_license_dir)
        else:
            ROOT_DIR = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
            fs_license_dir = ROOT_DIR
            print(fs_license_dir)

        self.run_fastsurfer(
            fastsurfer_script_path=fastsurfer_script_path,
            subject_dir=filepath,
            output_dir=self.output_path,
            t1w_file=filename,
            derivatives_dir=derivatives,
            fs_license_name="FreeSurfer_license.txt",
            fs_license_dir=fs_license_dir,
        )

        atlas_dir = os.path.join(
            self.output_path,
            derivatives,
            "mri",
        )
        atlas_name = "aparc.DKTatlas+aseg.deep.mgz"
        # atlas_name = "aseg.auto_noCCseg.mgz"
        hdr, atlas = read_nifti_file(src=os.path.join(atlas_dir, atlas_name))

        data = dict()
        for _roi in labels:
            for hemisphere in ["left", "right"]:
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
                    ) = segment_roi(
                        src=atlas, structure=_roi, hemisphere=hemisphere
                    )
                    portion_data = {
                        f"{_roi[:3].lower()}_vol_{hemisphere[0]}": volume,
                        f"{_roi[:3].lower()}_wid_{hemisphere[0]}": width,
                        f"{_roi[:3].lower()}_len_{hemisphere[0]}": length,
                        f"{_roi[:3].lower()}_hei_{hemisphere[0]}": height,
                        f"{_roi[:3].lower()}_area_{hemisphere[0]}": surface_area,
                    }
                    data.update(portion_data)
                    save(
                        src=roi,
                        filename=(_roi + ".nii.gz"),
                        header=hdr,
                        affine=self.affine,
                        suffix=hemisphere,
                        filepath=atlas_dir,
                    )
                except Exception as e:
                    print(e)
                    continue
        subj_id = filename.split("_")[0]
        subj_id = subj_id.split("-")[-1]
        row = get_match_csv_line(target=f"{subj_id}_MR_{session}")
        data.update(
            {
                "subject": subj_id,
                "session": int(session.split("d")[-1]),
                "age": row["Age"],
                "gender": row["Gender"],
                "AD": row["dx1"],
            }
        )

        save_statistics(data=data, output_dir=self.output_dir)
        self.convert_mgz_to_nii(
            output_dir=self.output_path, subject_id=derivatives, replace=False
        )

    def run_alt(self):
        config = self.config
        pipe_settings = config["pipeline"]
        header, img, affine, mask = self.load_image(subject_path=self.subject)
        engine = Engine(pipeline_settings=pipe_settings)
        engine.stored_result = (img, mask)
        engine.affine = affine
        # Preproc step
        engine.execute(
            func=call_background_stripping,
            process_settings=config["background-stripping"],
        )
        engine.execute(
            func=call_n4_bias_field_correction,
            process_settings=config["bias-field-correction"],
        )
        engine.execute(
            func=call_denoise_method, process_settings=config["denoise"]
        )
        # Skull stripping, parcelation and segmentation steps
        engine.execute(
            func=call_fastsurfer, process_settings=config["fast-surfer"]
        )
        # Rois extraction
        engine.execute(
            func=call_rois_extraction,
            process_settings=config["rois-extraction"],
        )
        # Hippocampus region (hpcr) extractions
        engine.execute(
            func=call_hpcr_mask_extraction,
            process_settings=config["hpcr-mask-extraction"],
        )
        engine.execute(
            func=call_hpcr_image_extraction,
            process_settings=config["hpcr-image-extraction"],
        )
        engine.execute(
            func=call_hpcr_wm_extraction,
            process_settings=config["hpcr-wm-extraction"],
        )
        # Statiscs extraction
        engine.execute(
            func=call_stats_extraction,
            process_settings=config["stats-extraction"],
        )


if __name__ == "__main__":
    subject = (
        "/home/andre/gitworkspace/ENACOM/FINEP/TESTES/data/"
        "sub-OAS31139/ses-d0533/anat/"
        "sub-OAS31139_ses-d0533_T1w.nii.gz"
    )

    output_dir = (
        "/home/andre/gitworkspace/ENACOM/FINEP/"
        "finep_alzheimer/notebooks/data"
    )

    prep = FINEPrep(subject=subject, output_dir=output_dir)

    prep.run_alt()
    # prep.run_fastsurfer(
    #     fastsurfer_script_path="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/fastsurfer.sh",
    #     subject_dir="/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/OAS30007",
    #     output_dir="/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/OAS30007",
    #     t1w_file="sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
    #     derivatives_dir="fs_d0061",
    #     fs_license_name="FreeSurfer_license.txt",
    #     fs_license_dir="/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer",
    # )
