import csv
import os


def convert_subj_file_to_fs_namespace(file_path: str, output_path: str = None):
    output = []
    with open(file_path, "r") as file:
        csv_file = csv.reader(file)
        filename = os.path.basename(file_path).split(str(os.sep))[-1]
        for row in csv_file:
            output.append(row[0].replace("MR", "Freesurfer53"))

    output_name = (
        filename.split(".")[0] + "_FreeSurfer." + filename.split(".")[1]
    )

    if not output_path:
        output_path = "./"

    with open(output_path + output_name, "w") as output_file:
        writer = csv.writer(
            output_file,
            delimiter=",",
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
        )

        for row in output:
            writer.writerow([row])
    print("Done!")
