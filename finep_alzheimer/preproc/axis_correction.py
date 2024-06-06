import os
from collections import Counter
from copy import deepcopy

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

DIRNAMES = ["axial", "coronal", "sagittal"]


def make_axis_dirs(settings: dict) -> str:
    """
    Create directories for axis correction output.

    This function creates directories for storing output related to axis
    correction. The base directory and subdirectories are created based on
    settings provided in the `settings` dictionary.

    Parameters
    ----------
    settings : dict
        A dictionary containing settings including the base directory for
        output validation.

    Returns
    -------
    str
        The path to the base directory for axis correction output.

    Notes
    -----
    - The base directory for axis correction output is created under the
      directory specified by the "OUTPUT_VALIDATION_DIR" setting in the
      `settings` dictionary.
    - Subdirectories are created within the base directory using names
      specified in the `DIRNAMES` list.
    """
    BASEDIR = os.path.join(
        settings["OUTPUT_VALIDATION_DIR"], "axis_correction"
    )
    os.makedirs(BASEDIR, exist_ok=True)
    for dir_name in DIRNAMES:
        os.makedirs(os.path.join(BASEDIR, dir_name), exist_ok=True)

    return BASEDIR


def save_slices(src: np.ndarray, plane: str, base_dir: str):
    """
    Save slices of a 3D numpy array as images.

    This function saves slices of a 3D numpy array in the specified plane
    (sagittal, coronal, or axial) as image files in a specified directory.
    The images saved are centered around the middle slice of the array.

    Parameters
    ----------
    src : np.ndarray
        The 3D numpy array to be sliced and saved as images.
    plane : str
        The plane in which to slice the array. Valid values are "sagittal",
        "coronal", and "axial".
    base_dir : str
        The base directory where the slices will be saved.

    Returns
    -------
    None

    Notes
    -----
    - The output directory for the slices is created by combining `base_dir`
      and `plane`.
    - The function saves slices centered around the middle slice of the array.
    - Each slice is normalized to the range [0, 255] and saved as a JPEG file.
    """
    OUTPUT_DIR = os.path.join(base_dir, plane)

    data = deepcopy(src)

    if plane == "sagittal":
        slices = data.transpose(1, 2, 0)
    elif plane == "coronal":
        slices = data.transpose(0, 2, 1)
    elif plane == "axial":
        slices = data

    center_slice = slices.shape[2] // 2

    # Save images with the center slice as parameter
    for i in range(center_slice - 5, center_slice + 6):
        slice_image = slices[:, :, i]
        slice_image = (
            (slice_image - np.min(slice_image))
            / (np.max(slice_image) - np.min(slice_image))
            * 255
        ).astype(np.uint8)
        slice_filename = os.path.join(OUTPUT_DIR, f"slice_{i}.jpg")
        cv2.imwrite(slice_filename, slice_image)


def single_image_prediction(file, model):
    """
    Perform prediction on a single image using a pre-trained model.

    This function reads an image from the specified file path, preprocesses it,
    and makes predictions using the provided pre-trained model. The predicted
    class is returned.

    Parameters
    ----------
    file : str
        The file path to the image.
    model : keras.Model
        The pre-trained Keras model used for prediction.

    Returns
    -------
    int
        The predicted class for the image.

    Notes
    -----
    - The image is loaded using OpenCV (`cv2.imread`) and converted to grayscale.
    - The image is resized to match the input size expected by the model.
    - Pixel values are normalized to the range [0, 1].
    - The model predicts the class probabilities for the image.
    - The predicted class is determined as the index of the class with the
      highest probability.
    """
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
    """
    Rearrange the axes of a 3D numpy array based on prediction results.

    This function transposes the axes of a 3D numpy array (image) according to
    the most common prediction values provided in the `predictions` dictionary.
    If a prediction value appears 6 or more times, it is considered valid and
    used to determine the new axis order.

    Parameters
    ----------
    img : np.ndarray
        The 3D numpy array to be transposed.
    predictions : dict
        A dictionary containing prediction values for each axis. The keys are
        "sagittal", "coronal", and "axial", and the values are lists of
        predicted axis indices.

    Returns
    -------
    np.ndarray
        The transposed 3D numpy array.

    Notes
    -----
    - The function determines the most common value for each axis in the
      predictions dictionary.
    - If the most common value for an axis appears 6 or more times, it is
      used to determine the new order of the axes.
    - The image is then transposed according to the determined axis order.
    """
    result = {}

    output_img = np.zeros_like(img)
    # Determine the most common value in each list
    for key, values in predictions.items():
        # Count the frequency of each value in the list
        count = Counter(values)
        # Find the value with the highest frequency
        most_common_value, most_common_count = count.most_common(1)[0]

        # If the frequency is 6 or more, assign the most common value
        if most_common_count >= 6:
            result[key] = most_common_value

    # Create a list for the axes in the correct order
    transpose_axes = [result[key] for key in ["sagittal", "coronal", "axial"]]
    # Find the index of the axis that should be transposed to the first position
    transpose_index = transpose_axes.index(0)
    if transpose_index == 0:
        for slc in range(256):
            output_img[:, :, slc] = img[slc, :, :]
    elif transpose_index == 1:
        for slc in range(256):
            output_img[:, :, slc] = img[:, slc, :]
    else:
        for slc in range(256):
            output_img[:, :, slc] = img[:, :, slc]

    return output_img


def axis_correction(src: str, settings: dict):
    """
    Perform axis correction on a NIfTI image based on model predictions.

    This function corrects the axes of a NIfTI image using predictions from
    a pre-trained model. The image is sliced, predictions are made for each
    slice, and the image is transposed according to the predicted axis
    orientations.

    Parameters
    ----------
    src : str
        The file path to the source NIfTI image.
    settings : dict
        A dictionary containing various settings, including paths to models
        and directories for output.

    Returns
    -------
    None

    Notes
    -----
    - The function creates necessary directories for storing sliced images.
    - A pre-trained model is loaded to make predictions for the axis
      orientation.
    - The image is sliced along three planes (axial, coronal, sagittal) and
      predictions are made for each slice.
    - The image is transposed based on the most common predictions.
    - The transposed image is saved back to the original file path.
    """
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
    predictions = {"axial": [], "coronal": [], "sagittal": []}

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

    nifti = nib.Nifti1Image(img_transposed, raw_img.affine, raw_img.header)
    nib.save(nifti, filename=src)
