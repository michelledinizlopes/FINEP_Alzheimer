import pytest

from finep_alzheimer.utils.utils import (
    get_paths_and_params_from_subject_file,
    regex_path_match,
)


@pytest.mark.utils_utils
@pytest.mark.parametrize(
    "file_path, expected",
    [
        [
            "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
            ("OAS30007", "d0061", "01"),
        ],
        [
            "/home/user/sub-OAS30007_sess-d3807_T1w.nii.gz",
            ("OAS30007", "d3807", None),
        ],
    ],
)
def test_regex_path_match_extract_the_expected_infos_from_an_OASIS_file_name(
    file_path,
    expected,
):
    response = regex_path_match(file_path)

    assert response == expected


@pytest.mark.utils_utils
@pytest.mark.parametrize(
    "file_path, expected",
    [
        [
            "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
            (
                {
                    "SUBJ_PATH": "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
                    "OUTPUT_DIR": "/home/user",
                    "FILENAME": "sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
                    "SUBJ_ID": "OAS30007",
                    "SESSION": "d0061",
                    "DSESSION": "d0061",
                    "RUN": "01",
                    "OUTPUT_SUBJ_DIR": "/home/user/sub-OAS30007",
                    "OUTPUT_DSESSION_DIR": "/home/user/sub-OAS30007/fs_d0061",
                    "OUTPUT_MRI_DIR": "/home/user/sub-OAS30007/fs_d0061/mri",
                    "OUTPUT_ROIS_DIR": "/home/user/sub-OAS30007/fs_d0061/rois",
                    "OUTPUT_HPCR_DIR": "/home/user/sub-OAS30007/fs_d0061/hpcr",
                    "OUTPUT_PREPROC_DIR": "/home/user/sub-OAS30007/fs_d0061/preproc",
                }
            ),
        ],
    ],
)
def test_get_paths_and_params_from_subject_file_returns_expected_paramters(
    file_path,
    expected,
):
    response = get_paths_and_params_from_subject_file(file_path)

    assert response == expected
