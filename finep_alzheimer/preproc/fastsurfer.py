import subprocess


def run_fastsurfer(
    fastsurfer_script_path: str,
    subject_dir: str,
    output_dir: str,
    t1w_file: str,
    derivatives_dir: str,
    fs_license_dir: str,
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
