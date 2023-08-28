import os
import subprocess

from finep_alzheimer.preproc.background_stripping import background_strip
from finep_alzheimer.preproc.bias_correction import bias_field_correction
from finep_alzheimer.preproc.denoise import denoise_method
from finep_alzheimer.utils.nifti import mgz2nii, read_nifti_file, save
from finep_alzheimer.utils.utils import get_subject

if __name__ == "__main__":
    # subj = get_subject(sub="30035")
    subj = "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/raw/sub-OAS30007_ses-d1636_T1w.nii.gz"
    header, raw, affine = read_nifti_file(src=subj, return_affine=True)
    no_bg, head_mask = background_strip(src=raw)
    bias = bias_field_correction(src=no_bg, head_mask=head_mask)
    params = {
        "tv": {"weight": 3, "channel_axis": -1},
        "bilateral": {
            "sigma_color": 0.05,
            "sigma_spatial": 15,
            "channel_axis": -1,
        },
        "wavelet": {
            "channel_axis": -1,
            "rescale_sigma": True,
            "mode": "hard",
        },
    }
    denoised = denoise_method(src=bias, method="tv", **params["tv"])

    filename = subj.split("/")[-1]
    subj_id = filename.split("_")[0]
    base = (
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/"
        + "notebooks/data/output"
    )
    base = os.path.join(base, subj_id)
    save(
        src=head_mask,
        filename=filename,
        header=header,
        affine=affine,
        suffix="HeadMask",
        filepath=base,
    )
    save(
        src=no_bg,
        filename=filename,
        header=header,
        affine=affine,
        suffix="NoBackground",
        filepath=base,
    )
    save(
        src=bias,
        filename=filename,
        header=header,
        affine=affine,
        suffix="BiasFieldCorrected",
        filepath=base,
    )
    denoised_path = save(
        src=denoised,
        filename=filename,
        header=header,
        affine=affine,
        suffix="Denoised",
        filepath=base,
    )

    splitted_path = denoised_path.split("/")
    file_name = splitted_path.pop()
    file_path = os.path.join(os.sep, *splitted_path)
    # Define the variables
    subject_dir = file_path
    output_dir = file_path
    fs_license_dir = "/home/andre/gitworkspace/ENACOM/FINEP/FASTSURFER"
    fs_license_name = "license.txt"
    t1w_file = file_name
    subject_id = "fastsurfer"

    # Command to call the shell script with arguments
    command = [
        "bash",
        "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/finep_alzheimer/fastsurfer.sh",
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
        subject_id,
    ]

    # Run the script using subprocess
    subprocess.run(command)

    with os.scandir(os.path.join(output_dir, subject_id, "mri")) as scan:
        for i in scan:
            if i.is_file():
                if i.name.endswith(".mgz"):
                    mgz2nii(
                        mgz_path=i.path,
                        output_path=i.path.split(f"/{i.name}")[0],
                    )
                    os.remove(i.path)
