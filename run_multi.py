import csv
import logging
import os

from finep_alzheimer.core.logger import setup_logger
from finep_alzheimer.fineprep import FINEPrep


# Function to run the pipeline for a given image
def run_pipeline(image_path, output_dir):
    # Replace this with your actual pipeline logic
    prep = FINEPrep(subject=image_path, output_dir=output_dir)
    prep.run()


# Function to process a directory and update CSV
def process_directory(root_dir, output_dir, csv_path, csv_writer):
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith("T1w.nii.gz"):
                image_path = os.path.join(subdir, file)

                # Skip if image path is already in CSV
                if image_path_in_csv(image_path, csv_path):
                    continue

                try:
                    run_pipeline(image_path, output_dir)
                    status = 1  # Success
                    error = ""
                    logging.debug(f"{image_path} (OK)")
                except Exception as e:
                    status = 0  # Failure
                    error = str(e)
                    logging.debug(f"{image_path} (ERROR) - {error}")

                # Write to CSV
                csv_writer.write([image_path, status, error])


# Function to check if image path is in the CSV
def image_path_in_csv(image_path, csv_path):
    if not os.path.exists(csv_path):
        return False

    with open(csv_path, "r") as csv_file:
        csv_reader = csv.reader(csv_file)
        for row in csv_reader:
            if row and row[0] == image_path:
                return True
    return False


# Main script
root_directory = "/home/michelle/OASIS3_FULL"
output_directory = "/home/michelle/FINEP/OUTPUTS/FINEPrep_OASIS/OASIS3"
csv_file_path = os.path.join(output_directory, "run_status.csv")
logging_file_path = os.path.join(output_directory, "logging.log")

setup_logger(filename=logging_file_path)

# Create CSV file if not exists
if os.path.exists(csv_file_path) is False:
    with open(csv_file_path, mode="w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["image_path", "status", "error"])


with open(csv_file_path, mode="a") as csv_file:
    csv_writer = csv.writer(csv_file)
    # Process the directory and update CSV
    process_directory(
        root_directory, output_directory, csv_file_path, csv_writer
    )
