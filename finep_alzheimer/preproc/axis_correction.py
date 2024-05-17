import os
from collections import Counter
from copy import deepcopy

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

DIRNAMES = ["sagittal", "coronal", "axial"]


def make_axis_dirs(settings: dict):
    BASEDIR = os.path.join(settings["OUTPUT_VALIDATION_DIR"], "axis_correctio")
    os.makedirs(BASEDIR, exist_ok=True)
    for dir_name in DIRNAMES:
        os.makedirs(os.path.join(BASEDIR, dir_name), exist_ok=True)

    return BASEDIR


def save_slices(src: np.ndarray, plane: str, base_dir: str):
    OUTPUT_DIR = os.path.join(base_dir, plane)

    data = deepcopy(src)

    if plane == "sagittal":
        slices = data.transpose(1, 2, 0)
    elif plane == "coronal":
        slices = data.transpose(0, 2, 1)
    elif plane == "axial":
        slices = data

    center_slice = slices.shape[2] // 2

    # save images with the center slice as parameter
    for i in range(center_slice - 5, center_slice + 6):
        slice_image = slices[:, :, i]
        slice_image = (
            (slice_image - np.min(slice_image))
            / (np.max(slice_image) - np.min(slice_image))
            * 255
        ).astype(np.uint8)
        slice_filename = os.path.join(OUTPUT_DIR, f"slice_{i}.jpg")
        cv2.imwrite(slice_filename, slice_image)


# Define a function to predict a single image
def single_image_prediction(file, model):
    image = cv2.imread(file)
    image = cv2.resize(image, (256, 256))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_arr = img_to_array(image)
    img_arr = img_arr / 255.0
    np_image = np.expand_dims(img_arr, axis=0)

    # Assuming your model is already loaded, you can make predictions
    pred_value = model.predict(np_image)
    predicted_class = np.argmax(pred_value, axis=1)[0]

    return predicted_class


def axis_transpose(img: np.ndarray, predictions: dict):
    result = {}
    # Determina o valor predominante em cada lista
    for key, values in predictions.items():
        # Conta a frequência de cada valor na lista
        count = Counter(values)
        # Encontra o valor com a maior frequência
        most_common_value, most_common_count = count.most_common(1)[0]

        # Se a frequência for 6 ou mais, atribui o valor predominante
        if most_common_count >= 6:
            result[key] = most_common_value

    # Mapeia cada corte ao índice correto
    # correct_indices = {"sagittal": 0, "coronal": 1, "axial": 2}

    # Cria uma lista para os eixos na ordem correta
    transpose_axes = [result[key] for key in ["sagittal", "coronal", "axial"]]
    # Cria um exemplo de array numpy para rearanjar
    # Rearranja o array numpy usando transpose
    rearranged_array = img.transpose(transpose_axes)

    return rearranged_array


def axis_correction(src: str, settings: dict):
    BASEDIR = make_axis_dirs(settings=settings)
    MODELPATH = os.path.join(
        settings["MODELS_BASE_DIR"],
        "axis_correction",
        "axis_model.h5",
    )
    # Load model
    model = load_model(MODELPATH)

    raw_img = nib.load(src)
    img = raw_img.get_fdata()

    # Initialize lists to store image paths, labels, and predictions
    predictions = {"sagittal": [], "coronal": [], "axial": []}

    for cut in DIRNAMES:
        save_slices(src=img, plane=cut, base_dir=BASEDIR)

        directory = os.path.join(BASEDIR, cut)
        # Loop through all files in the folder
        for filename in os.listdir(directory):
            if filename.endswith(".jpg"):
                # Build the full image path
                image_path = os.path.join(directory, filename)
                # Predict the class for the image
                predicted_class = single_image_prediction(image_path, model)

                predictions[cut].append(predicted_class)

    img_transposed = axis_transpose(img=img, predictions=predictions)

    nifti = nib.Nifti1Image(img_transposed, raw_img.affine, raw_img.head)
    nib.save(nifti, filename=src)
