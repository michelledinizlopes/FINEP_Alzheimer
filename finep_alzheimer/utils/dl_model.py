import cv2
import numpy as np
import torch


def load_model(modelpath: str):
    model = torch.load(modelpath, map_location=torch.device("cpu"))

    return model


def generate_and_predict(model, slice_data, threshold):
    model.eval()
    with torch.no_grad():
        try:
            slice_data = np.uint8(255 * (slice_data / np.max(slice_data)))
            image = cv2.cvtColor(slice_data, cv2.COLOR_GRAY2RGB)
            image = image.astype("float32") / 255
            image = cv2.resize(image, (256, 256))
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
            image = torch.from_numpy(image).to("cpu")

            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()

            pred_mask = pred_mask > threshold
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))

            return pred_mask

        except Exception as e:
            print(f"Error processing image: {e}")
