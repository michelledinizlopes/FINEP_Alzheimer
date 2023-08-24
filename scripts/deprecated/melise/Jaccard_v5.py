#!/usr/bin/env python
# coding: utf-8

# In[46]:


import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import image as nii
from nilearn import plotting
from sklearn.metrics import jaccard_score

# In[108]:


raw_img = (
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/ID44_T1w/"
    + "OAS30007/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz"
)
mask1_path = (
    "/home/andre/gitworkspace/ENACOM/FINEP/"
    + "finep_alzheimer/finep_alzheimer/utils/"
    + "melise/OAS30007_sesd0061_run-01_T1W_60_74.nii.gz"
)  # mascara manual
mask2_path = (
    "/home/andre/gitworkspace/ENACOM/FINEP/"
    + "finep_alzheimer/finep_alzheimer/utils/"
    + "melise/teste_3_mask.nii.gz"
)  # mascara fast surfer alinhada que foi alinhada

mask1 = nib.load(mask1_path).get_fdata()
mask2 = nib.load(mask2_path).get_fdata()

print(mask1.shape)
print(mask2.shape)


# In[109]:


# Rotaciona no eixo sagital-vendo se eu tava comparando laranja
# com laranja também, repeti pros três eixos

# Sagital Mask 1

rotated_mask1_x = np.rot90(mask1, 1, axes=(1, 2))
slice_index_1 = 105
slice_mask1_x = rotated_mask1_x[slice_index_1, :, :]
plt.imshow(slice_mask1_x, cmap="gray")
plt.title("Rotated Mask1_X Slice {}".format(slice_index_1))
plt.show()


# In[110]:


# Sagital mask 2
rotated_mask2_x = np.rot90(mask2, 1, axes=(1, 2))

slice_index_2 = 105

slice_mask2_x = rotated_mask2_x[slice_index_2, :, :]

plt.imshow(slice_mask2_x, cmap="gray")
plt.title("Rotated Mask1_X Slice {}".format(slice_index_2))
plt.show()


# In[111]:


# Coronal mask 2
rotated_mask2_y = np.rot90(mask2, 4, axes=(0, 2))
slice_index_2 = 103
slice_mask2_y = rotated_mask2_y[:, slice_index_2, :]
plt.imshow(slice_mask2_y, cmap="gray")
plt.title("Rotated Mask2_Y Slice {}".format(slice_index_2))
plt.show()


# In[112]:


# Coronal mask 1
rotated_mask1_y = np.rot90(mask1, 4, axes=(0, 2))
slice_index_2 = 103
slice_mask1_y = rotated_mask1_y[:, slice_index_2, :]
plt.imshow(slice_mask1_y, cmap="gray")
plt.title("Rotated Mask1_Y Slice {}".format(slice_index_2))
plt.show()


# In[113]:


# Axial Mask 1

rotated_mask1_z = np.rot90(mask1, 4, axes=(0, 1))
slice_index_3 = 115
slice_mask1_z = rotated_mask1_z[:, :, slice_index_3]
plt.imshow(slice_mask1_z, cmap="gray")
plt.title("Rotated Mask1_z Slice {}".format(slice_index_3))
plt.show()


# In[115]:


# Axial Mask 2

slice_index_3 = 115
slice_mask2_z = mask2[:, :, slice_index_3]
plt.imshow(slice_mask2_z, cmap="gray")
plt.title("Rotated Mask2_z Slice {}".format(slice_index_3))
plt.show()


# In[120]:


# Aqui começa o Jaccard, pra facilitar eu deixei os mesmos slices
# que plotei ali em cima

# Segue lista de slices comparáveis, ou seja que eu fiz máscara a
# mão no sagital: 50-73 e 100-119

# Jaccard pro eixo sagital

slice_index_7 = 105
slice_index_8 = 105
mask1_slice_flat_sagital = (
    (mask1[slice_index_7, :, :] > 0).astype(int).flatten()
)
mask2_slice_flat_sagital = (
    (mask2[slice_index_8, :, :] > 0).astype(int).flatten()
)

jaccard_coefficient1 = jaccard_score(
    mask1_slice_flat_sagital, mask2_slice_flat_sagital
)


print("Jaccard coefficient Sagital", jaccard_coefficient1)


# In[121]:


# Coronal

# É o eixo com alterações mais significativas no Jaccard geralmente,
# especialmente porque é o eixo com mais sulcos cerebrais
# Que eu peguei na mão e o fast surfer passa direto
# Slices testáveis: 95-129

slice_index_10 = 103
slice_index_11 = 103

mask1_slice = mask1[:, slice_index_10, :]
mask2_slice = mask2[:, slice_index_11, :]


mask1_slice_flat_coronal = (mask1_slice > 0).astype(int).flatten()
mask2_slice_flat_coronal = (mask2_slice > 0).astype(int).flatten()

# Calculate the Jaccard coefficient
jaccard_coefficient2 = jaccard_score(
    mask1_slice_flat_coronal, mask2_slice_flat_coronal
)

print("Jaccard coefficient Coronal:", jaccard_coefficient2)


# In[118]:


# Jaccard axial
# Sices testáveis: 92-123

slice_index_12 = 115
slice_index_13 = 115


mask1_slice = mask1[:, :, slice_index_12]
mask2_slice = mask2[:, :, slice_index_13]


mask1_slice_flat_axial = (mask1_slice > 0).astype(int).flatten()
mask2_slice_flat_axial = (mask2_slice > 0).astype(int).flatten()

# Calculate the Jaccard coefficient
jaccard_coefficient3 = jaccard_score(
    mask1_slice_flat_axial, mask2_slice_flat_axial
)

print("Jaccard coefficient Axial:", jaccard_coefficient3)


# In[ ]:


# Daqui pra baixo eu deixei uns plots da nilearn se quiser
# comparar a diferença entre máscaras a mão
# e no fastsurfer sobre a ressonância
# Máscaras feitas a mão por mim

img = nii.mean_img(raw_img)
img2 = nii.mean_img(mask1_path)
view = plotting.view_img(img2, bg_img=img, opacity=0.3)
view.open_in_browser()


# In[122]:


# Daqui pra baixo eu deixei uns plots da nilearn se quiser
# comparar a diferença entre máscaras a mão
# e no fastsurfer sobre a ressonância
# Máscaras fastsurfer
# Mascaras Fast Surfer
img = nii.mean_img(raw_img)
img2 = nii.mean_img(mask2_path)
view2 = plotting.view_img(img2, bg_img=img, opacity=0.3)
view2.open_in_browser()


# In[ ]:
