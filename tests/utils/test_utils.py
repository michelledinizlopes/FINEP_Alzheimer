import pytest

from finep_alzheimer.utils.utils import (
    get_paths_and_params_from_subject_file,
    regex_path_match,
)

EXPECTED = {
    "AGE": 100,
    "DSESSION": "d0061",
    "FILENAME": "sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
    "GENDER": 0,
    "MODELS_BASE_DIR": "/home/andre/gitworkspace/ENACOM/FINEP/ALZHEIMER/FINEP-Alzheimer/models",
    "OUTPUT_DIR": "/home/user",
    "OUTPUT_DSESSION_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061",
    "OUTPUT_HPCR_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/hpcr",
    "OUTPUT_MRI_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/mri",
    "OUTPUT_PREPROC_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/preproc",
    "OUTPUT_ROIS_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/rois",
    "OUTPUT_STATS_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/stats",
    "OUTPUT_SUBJ_DIR": "/home/user/sub-OAS30007/run_01",
    "OUTPUT_VALIDATION_DIR": "/home/user/sub-OAS30007/run_01/fs_d0061/validation",
    "RUN": "01",
    "SESSION": "0061",
    "SUBJ_ID": "OAS30007",
    "SUBJ_PATH": "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
}


@pytest.mark.utils_utils
@pytest.mark.parametrize(
    "file_path, expected",
    [
        [
            "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
            ("OAS30007", "0061", "01"),
        ],
        [
            "/home/user/sub-OAS30007_sess-d3807_T1w.nii.gz",
            ("OAS30007", "3807", None),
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
def test_get_paths_and_params_from_subject_file_returns_expected_paramters():
    params = {
        "age": 100,
        "run": "01",
        "gender": 0,
        "session": None,
        "subj_id": None,
        "subj_path": "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
    }
    response = get_paths_and_params_from_subject_file(**params)

    assert response == EXPECTED


@pytest.mark.utils_utils
@pytest.mark.parametrize(
    "params, expected",
    [
        [
            (
                {
                    "age": 100,
                    "run": "01",
                    "gender": 0,
                    "session": None,
                    "subj_id": "OAS30007",
                    "subj_path": "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
                }
            ),
            "If the 'subj_id' object is passed as a parameter, 'session' is required.",
        ],
        [
            (
                {
                    "age": 100,
                    "run": "01",
                    "gender": 0,
                    "session": "0061",
                    "subj_id": None,
                    "subj_path": "/home/user/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz",
                }
            ),
            "If the 'session' object is passed as a parameter, 'subj_id' is required.",
        ],
        [
            (
                {
                    "age": 100,
                    "run": "01",
                    "gender": 0,
                    "session": None,
                    "subj_id": None,
                    "subj_path": "/home/user/subO30007_se0061_ru01_T1w.nii.gz",
                }
            ),
            "If the Nifti file name is not in OASIS3 pattern, 'subject_id' and 'session' parameters are required.",
        ],
    ],
)
def test_get_paths_and_params_from_subject_file_raises_when_expected_params_are_not_passed(
    params, expected
):
    with pytest.raises(ValueError, match=expected):
        get_paths_and_params_from_subject_file(**params)
