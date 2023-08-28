import os

from finep_alzheimer.utils.nifti import mgz2nii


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
        If set as True will remove the original mgz files. Defaults
        to False.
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
