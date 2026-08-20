import cv2
import numpy as np
import torch


def load_model(modelpath: str):
    """
    Load a PyTorch model from a file.

    This function loads a pre-trained PyTorch model from the specified file.

    Parameters
    ----------
    modelpath : str
        The path to the file containing the pre-trained model.

    Returns
    -------
    torch.nn.Module
        The loaded PyTorch model.

    Notes
    -----
    - The `modelpath` argument should point to the location of the saved model
      file.
    - The loaded model is returned and can be used for inference or further
      training.
    """
    model = torch.load(modelpath, map_location=torch.device("cpu"), weights_only=False)

    return model


def generate_and_predict(model, slice_data, threshold):
    """
    Generate and predict masks using a PyTorch model.

    This function generates and predicts masks for input slice data using a
    pre-trained PyTorch model. The input slice data is preprocessed, passed
    through the model, and the predicted mask is generated.

    Parameters
    ----------
    model : torch.nn.Module
        The pre-trained PyTorch model used for prediction.
    slice_data : np.ndarray
        The input slice data for which the mask will be predicted.
    threshold : float
        The threshold value for binarizing the predicted mask.

    Returns
    -------
    np.ndarray
        The predicted binary mask.

    Notes
    -----
    - The input `slice_data` should be a 2D numpy array representing a single
      slice of image data.
    - The `threshold` argument determines the threshold value for binarizing
      the predicted mask. Only values above this threshold will be considered
      as foreground.
    """
    model.eval()
    with torch.no_grad():
        try:
            # Convert slice data to uint8 and normalize
            slice_data = np.uint8(255 * (slice_data / np.max(slice_data)))
            # Convert grayscale image to RGB
            image = cv2.cvtColor(slice_data, cv2.COLOR_GRAY2RGB)
            # Normalize image to range [0, 1]
            image = image.astype("float32") / 255
            # Resize image to input size expected by the model
            image = cv2.resize(image, (256, 256))
            # Transpose image to match PyTorch format (C, H, W)
            image = np.transpose(image, (2, 0, 1))
            # Add batch dimension
            image = np.expand_dims(image, 0)
            # Convert image to PyTorch tensor and move to CPU
            image = torch.from_numpy(image).to("cpu")

            # Perform forward pass through the model
            pred_mask = model(image).squeeze()
            # Apply sigmoid activation function
            pred_mask = torch.sigmoid(pred_mask)
            # Move mask back to CPU and convert to numpy array
            pred_mask = pred_mask.cpu().numpy()

            # Binarize mask using threshold
            pred_mask = pred_mask > threshold
            # Convert mask to uint8
            pred_mask = pred_mask.astype(np.uint8)
            # Resize mask to original dimensions
            pred_mask = cv2.resize(pred_mask, (256, 256))

            return pred_mask

        except Exception as e:
            print(f"Error processing image: {e}")
