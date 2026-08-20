import csv
import logging
import os
import re

from finep_alzheimer.core.logger import setup_logger
from finep_alzheimer.fineprep import FINEPrep

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_age_data(csv_path):
    """
    Returns:
      exact:    {(oasis_id, days): age_rounded}
      baseline: {oasis_id: (baseline_days, baseline_age_float)}
                 baseline = visit with smallest days_to_visit that has valid age.
    """
    exact = {}
    per_subject = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                oasis_id = row["OASISID"].strip()
                days = int(row["days_to_visit"])
                age = float(row["age"])
            except (ValueError, KeyError):
                continue
            exact[(oasis_id, days)] = round(age)
            per_subject.setdefault(oasis_id, []).append((days, age))
    baseline = {}
    for oasis_id, visits in per_subject.items():
        visits.sort(key=lambda x: x[0])
        baseline[oasis_id] = visits[0]
    return exact, baseline


def estimate_age(subject_id, days, exact, baseline):
    """
    1) Exact match -> use directly.
    2) Linear extrapolation from earliest valid visit (baseline).
    3) No data for subject -> return (1, "fallback_no_data").
    """
    hit = exact.get((subject_id, days))
    if hit is not None:
        return hit, "exact"
    base = baseline.get(subject_id)
    if base is None:
        return 1, "fallback_no_data"
    base_days, base_age = base
    estimated = base_age + (days - base_days) / 365.25
    return max(1, round(estimated)), "estimated"


def load_gender_lookup(csv_path):
    """Returns dict: {oasis_id: gender_int}"""
    lookup = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                oasis_id = row["OASISID"].strip()
                gender = int(row["GENDER"])
                lookup[oasis_id] = gender
            except (ValueError, KeyError):
                continue
    return lookup


def parse_filename(filename):
    """
    Parse BIDS-style OASIS3 filename. Accepts:
      sub-OAS30007_ses-d0061_run-01_T1w.nii.gz   (with run)
      sub-OAS30126_ses-d2849_T1w.nii.gz           (no run)
      sub-OAS30959_sess-d4632_T1w.nii.gz          (sess typo)
    Returns (subject_id, session, run_id, days) or None.
    run_id is None when segment is absent.
    """
    subj_match = re.search(r"sub-(OAS\d+)", filename)
    sess_match = re.search(r"_ses(?:s{0,2})-d(\d+)_", filename)
    if not subj_match or not sess_match:
        return None
    subject_id = subj_match.group(1)
    days = int(sess_match.group(1))
    session = f"d{days:04d}"
    run_match = re.search(r"_run-(\d+)_", filename)
    run_id = run_match.group(1) if run_match else None
    return subject_id, session, run_id, days


def run_pipeline(image_path, output_dir, age, gender, subject_id, session, run_id):
    prep = FINEPrep(
        subject=image_path,
        age=age,
        gender=gender,
        subject_id=subject_id,
        session=session,
        run_id=run_id,
        output_dir=output_dir,
    )
    prep.run()


def process_directory(root_dir, output_dir, csv_path, age_exact, age_baseline, gender_lookup):
    logger = logging.getLogger(__name__)
    with open(csv_path, mode="a", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)

        for subdir, _, files in os.walk(root_dir):
            for file in files:
                if not file.endswith("T1w.nii.gz"):
                    continue

                image_path = os.path.join(subdir, file)

                if image_path_in_csv(image_path, csv_path):
                    continue

                parsed = parse_filename(file)
                if parsed is None:
                    csv_writer.writerow([image_path, 0, f"Filename pattern not matched: {file}", ""])
                    continue

                subject_id, session, run_id, days = parsed
                age, age_source = estimate_age(subject_id, days, age_exact, age_baseline)
                gender = gender_lookup.get(subject_id)

                if age_source == "estimated":
                    base = age_baseline.get(subject_id)
                    if base:
                        base_days, base_age = base
                        logger.info(
                            f"Age estimated for {subject_id} days={days}: age={age}"
                            f" (baseline {base_days}d={base_age:.1f}y)"
                        )
                elif age_source == "fallback_no_data":
                    logger.warning(f"No age data for {subject_id}; using fallback age=1")

                if gender is None:
                    csv_writer.writerow([image_path, 0, f"Gender not found for {subject_id}", age_source])
                    continue

                try:
                    run_pipeline(image_path, output_dir, age, gender, subject_id, session, run_id)
                    status = 1
                    error = ""
                except Exception as e:
                    status = 0
                    error = str(e)

                csv_writer.writerow([image_path, status, error, age_source])


def image_path_in_csv(image_path, csv_path):
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, "r") as csv_file:
        csv_reader = csv.reader(csv_file)
        for row in csv_reader:
            if row and row[0] == image_path:
                return True
    return False


root_directory = "/home/michelle/OASIS3_FULL"
output_directory = "/home/michelle/FINEP/OUTPUTS/FINEPrep_OASIS/OASIS3_v2"
csv_file_path = os.path.join(output_directory, "run_status.csv")
logging_file_path = os.path.join(output_directory, "logging.log")

age_exact, age_baseline = load_age_data(os.path.join(SCRIPT_DIR, "OASIS3_Completo.csv"))
gender_lookup = load_gender_lookup(os.path.join(SCRIPT_DIR, "OASIS3_demographics.csv"))

setup_logger(filename=logging_file_path)

if not os.path.exists(csv_file_path):
    with open(csv_file_path, mode="w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["image_path", "status", "error", "age_source"])

process_directory(root_directory, output_directory, csv_file_path, age_exact, age_baseline, gender_lookup)
