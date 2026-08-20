import os
from typing import Literal

import nibabel as nib
import numpy as np

from finep_alzheimer.core.config import load_config
from finep_alzheimer.core.engine import Engine
from finep_alzheimer.preproc import axis_correction, validation_dsmri
from finep_alzheimer.processes import (
    call_background_stripping,
    call_choroid_metrics,
    call_choroidal_rois_extraction,
    call_denoise_method,
    call_eyes_rois_extraction,
    call_fastsurfer,
    call_hpcr_gm_extraction,
    call_hpcr_image_extraction,
    call_hpcr_mask_extraction,
    call_hpcr_wm_extraction,
    call_model_prediction,
    call_n4_bias_field_correction,
    call_rois_extraction,
    call_stats_extraction,
    call_stats_normalization,
)
from finep_alzheimer.utils import (
    get_paths_and_params_from_subject_file as get_params,
)
from finep_alzheimer.utils import get_project_root
from finep_alzheimer.utils.nifti import read_nifti_file
from finep_alzheimer.utils.utils import add_suffix_to_filename


class FINEPrep:
    """
    FINEPrep is a class that provides functionalities for preprocessing
    and running the FINEPrep pipeline.

    Parameters
    ----------
    subject : str
        The path to the subject's data.
    age : int
        Age of the subject during the MRI scan.
    gender : int
        Biological sex of the subject (0 = male, 1 = female).
    subject_id : str, optional
        Identifier for the subject.
    session : str, optional
        Identifier for the MRI session number.
    run_id : str, optional
        Run number of the session.
    output_dir : str, optional
        The output path for storing the preprocessed images and results.
    settings_file : str, optional
        Path to the settings file for configuration.
    image_validation : bool, optional
        Indicates whether to use a modified DSMRI fork for image validation.
        Can be disabled by setting to False. Default is True.
    device_type : {'cpu', 'gpu'}, optional
        Device type to be used for processing. Default is 'cpu'.
    """

    def __init__(
        self,
        subject: str,
        age: int,
        gender: int,
        subject_id: str = None,
        session: str = None,
        run_id: str = None,
        output_dir: str = "",
        settings_file: str = "",
        image_validation: bool = True,
        device_type: Literal["cpu", "gpu"] = "cpu",
    ) -> None:
        self.age = age
        self.run_id = run_id
        self.gender = gender
        self.subject = subject
        self.session = session
        self.subject_id = subject_id
        self.output_dir = output_dir
        self.device_type = device_type
        self.image_validation = image_validation
        self.config = load_config(settings_file)
        self.config["pipeline"].update(
            get_params(
                age=self.age,
                run=self.run_id,
                gender=self.gender,
                session=self.session,
                subj_id=self.subject_id,
                subj_path=self.subject,
                output_dir=self.output_dir,
                create_subdirs=True,
            )
        )
        self.preproc_subject = None

    def load_image(self, subject_path: str, save: bool = True):
        """
        Loads an image and returns header, image data, affine, and a mask.

        Parameters
        ----------
        subject_path : str
            The path to the subject image.

        Returns
        -------
        tuple
            A tuple containing the header, image data, affine, and a mask.
        """
        header, img, affine = read_nifti_file(
            src=subject_path, return_affine=True, normalize=True
        )

        if save:
            pipe_settings = self.config["pipeline"]
            save_path = pipe_settings["OUTPUT_PREPROC_DIR"]
            filename = os.path.basename(self.subject)
            filename_out = os.path.join(
                save_path, add_suffix_to_filename(filename, "preproc")
            )
            self.preproc_subject = filename_out

            nifti_img = nib.Nifti1Image(img, affine, header=header)
            nib.save(nifti_img, filename_out)

        mask = np.zeros_like(img)
        return header, img, affine, mask

    def run(self):
        """
        Runs the data processing pipeline based on the provided configuration.

        This method loads the image, applies various processing steps, and
        executes the pipeline according to the specified configuration.

        Returns
        -------
        None
            The method executes the pipeline and does not return any value.
        """
        config = self.config
        pipe_settings = config["pipeline"]
        header, img, affine, mask = self.load_image(
            subject_path=self.subject, save=True
        )
        engine = Engine(pipeline_settings=pipe_settings, header=header)
        engine.stored_result = (img, mask)
        engine.raw_affine = affine

        # Axis correction
        axis_correction(src=self.preproc_subject, settings=pipe_settings)

        # Validation
        if self.image_validation:
            validation_dsmri(
                src=self.preproc_subject, pipe_settings=pipe_settings
            )

        # Preprocessing steps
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

        # Skull stripping, parcelation, and segmentation steps
        engine.execute(
            func=call_fastsurfer, process_settings=config["fast-surfer"]
        )

        # Choroidal ROIs extraction
        engine.execute(
            func=call_choroidal_rois_extraction,
            process_settings=config["choroidal-rois-extraction"],
        )

        # Eye ROIs extraction
        engine.execute(
            func=call_eyes_rois_extraction,
            process_settings=config["eyes-rois-extraction"],
        )

        # ROIs extraction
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

        engine.execute(
            func=call_hpcr_gm_extraction,
            process_settings=config["hpcr-gm-extraction"],
        )

        # Statistics extraction
        engine.execute(
            func=call_stats_extraction,
            process_settings=config["stats-extraction"],
        )

        # Statistics normalization
        engine.execute(
            func=call_stats_normalization,
            process_settings=config["stats-normalization"],
        )

        # Model prediction
        engine.execute(
            func=call_model_prediction,
            process_settings=config["model-prediction"],
        )

        # Choroid metrics measurements
        engine.execute(
            func=call_choroid_metrics,
            process_settings=config["choroid-metrics"],
        )


if __name__ == "__main__":
    age = 70
    gender = 1  # 0 = male; 1 = female
    root_path = get_project_root()
    output_relative_path = "data/output"
    image_relative_path = "data/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz"

    output_dir = os.path.join(root_path, output_relative_path)
    subject = os.path.join(root_path, image_relative_path)

    prep = FINEPrep(
        age=age,
        gender=gender,
        subject_id="F002",
        session="0002",
        run_id=None,
        subject=subject,
        output_dir=output_dir,
        image_validation=True,
    )

    prep.run()
