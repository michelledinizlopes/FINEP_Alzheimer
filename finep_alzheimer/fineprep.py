from typing import Literal

import numpy as np

from finep_alzheimer.core.config import load_config
from finep_alzheimer.core.engine import Engine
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
from finep_alzheimer.utils.nifti import read_nifti_file


class FINEPrep:
    """
    FINEPrep is a class that provides functionalities for preprocessing
    and running the FINEPrep pipeline.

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
            src=subject_path, return_affine=True
        )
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
        header, img, affine, mask = self.load_image(subject_path=self.subject)
        engine = Engine(pipeline_settings=pipe_settings)
        engine.stored_result = (img, mask)
        engine.affine = affine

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

        # Statistics extraction
        engine.execute(
            func=call_stats_extraction,
            process_settings=config["stats-extraction"],
        )


if __name__ == "__main__":
    subject = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/"
        "OAS30007/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz"
    )

    prep = FINEPrep(subject=subject)

    prep.run()

    # If you want to pass an output dir, comment the code above,
    # uncomment and try the code below

    # output_dir = (
    #     "/home/andre/gitworkspace/ENACOM/FINEP/TESTES/presentation/outputs"
    # )

    # prep = FINEPrep(subject=subject, output_dir=output_dir)

    # prep.run()
