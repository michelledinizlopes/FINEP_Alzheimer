#!/usr/bin/env python
# coding: utf-8

# In[73]:


# import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# from nilearn import image as nii
# from nilearn import plotting

# In[84]:


def display_slice(data, slice_idx, view):
    if view == "axial":
        plt.imshow(np.rot90(data[:, :, slice_idx]), cmap="gray")
    elif view == "coronal":
        plt.imshow(np.rot90(data[:, slice_idx, :]), cmap="gray")
    elif view == "sagital":
        plt.imshow(np.rot90(data[slice_idx, :, :]), cmap="gray")
    else:
        raise ValueError("Entrada Invalida")
    plt.axis("off")


mri_file = (
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/"
    + "OAS30007/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz"
)
mri_img = nib.load(mri_file)
mri_data = mri_img.get_fdata()


mask_file = mask1_path = (
    "/home/andre/gitworkspace/ENACOM/FINEP/"
    + "finep_alzheimer/finep_alzheimer/utils/"
    + "melise/OAS30007_sesd0061_run-01_T1W_60_74.nii.gz"
)  # mascara manual
mask_img = nib.load(mask_file)
mask_data = mask_img.get_fdata()

# Escolher slice e eixo
slice_idx = 105
view = "sagital"


overlay_data = np.zeros_like(mri_data)
overlay_data[mask_data > 0] = mri_data[mask_data > 0]


plt.subplot(1, 3, 1)
plt.title("MRI")
display_slice(mri_data, slice_idx, view)

plt.subplot(1, 3, 2)
plt.title("Brain Mask-Mão")
display_slice(mask_data, slice_idx, view)

plt.subplot(1, 3, 3)
plt.title("Masked MRI")
display_slice(overlay_data, slice_idx, view)


plt.tight_layout()

plt.show()


# In[86]:
def display_slice(data, slice_idx, view):
    if view == "axial":
        plt.imshow(np.rot90(data[:, :, slice_idx]), cmap="gray")
    elif view == "coronal":
        plt.imshow(np.rot90(data[:, slice_idx, :]), cmap="gray")
    elif view == "sagital":
        plt.imshow(np.rot90(data[slice_idx, :, :]), cmap="gray")
    else:
        raise ValueError("Entrada Invalida")
    plt.axis("off")


mri_file = raw_img = (
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/"
    + "OAS30007/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz"
)
mri_img = nib.load(mri_file)
mri_data = mri_img.get_fdata()


mask_file = (
    "/home/andre/gitworkspace/ENACOM/FINEP/"
    + "finep_alzheimer/finep_alzheimer/utils/"
    + "melise/teste_3_mask.nii.gz"
)  # mascara fast surfer alinhada que foi alinhada
mask_img = nib.load(mask_file)
mask_data = mask_img.get_fdata()

# Slice e eixo
slice_idx = 105
view = "sagital"

overlay_data = mri_data * mask_data


plt.subplot(1, 3, 1)
plt.title("MRI")
display_slice(mri_data, slice_idx, view)

plt.subplot(1, 3, 2)
plt.title("Brain Mask-Fast surfer")
display_slice(mask_data, slice_idx, view)


plt.subplot(1, 3, 3)
plt.title("Masked MRI")
display_slice(overlay_data, slice_idx, view)


plt.tight_layout()


plt.show()

# %%
