#!/usr/bin/env python
# coding: utf-8

# In[30]:


import nibabel as nib
import nilearn.image as nlimage

# adiciona a mascara a mão de referência (template) -deixei o diretorio da mascara a mão do meu PC
mask1_path = "/home/enacom/Mascaras_Mao/OAS30007/OAS30007_sesd0061_run-01_T1W_60_74.nii.gz"

# adiciona a mascara que vc quer adequar essa é a do OAS0007-D061-RUN01 pelo fast surfer
mask2_path = "/home/enacom/Downloads/mask.nii.gz"


mask1_img = nib.load(mask1_path)
mask2_img = nib.load(mask2_path)

# recomendado interpolação nearest pra esse tipo de dado binário
mask2_aligned_img = nlimage.resample_img(
    mask2_img,
    target_affine=mask1_img.affine,
    target_shape=mask1_img.shape,
    interpolation="nearest",
)


mask2_aligned_data = mask2_aligned_img.get_fdata()

# limito o eixo sagital pra 176 se não as mascaras ficam com tamanhos diferentes
mask2_cropped_data = mask2_aligned_data[0:176, :, :]


mask2_cropped_img = nib.Nifti1Image(mask2_cropped_data, mask1_img.affine)

# Salva o arquivo do fast surfer como um novo arquivo NIFTI
cropped_mask_path = "/home/enacom/Downloads/teste_3_mask.nii.gz"
mask2_cropped_img.to_filename(cropped_mask_path)


# In[19]:


# isso aqui eu fiz so pra comparar os header


nifti_path = "/home/enacom/Mascaras_Mao/OAS30007/OAS30007_sesd0061_run-01_T1W_60_74.nii.gz"
nifti_img = nib.load(nifti_path)


print(nifti_img.header)


# In[31]:


import nibabel as nib

# Load the NIfTI file
nifti_path = "/home/enacom/Downloads/teste_3_mask.nii.gz"
nifti_img = nib.load(nifti_path)

# Print the header information
print(nifti_img.header)


# In[ ]:
