import nibabel as nib
from nilearn import image as nii
from nilearn import plotting

# img = nii.mean_img(
#     "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30035/fs_d2218/mri/Hippocampus_both.nii.gz"
# )
# img2 = nii.mean_img(
#     "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30035/fs_d3850/mri/Hippocampus_both.nii.gz"
# )

img = nii.mean_img(
    "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30035/fs_d2218/mri/Hippocampus_both.nii.gz"
)
img2 = nii.mean_img(
    "/home/andre/gitworkspace/ENACOM/FINEP/finep_alzheimer/notebooks/data/output/sub-OAS30035/fs_d2218/mri/Hippocampus_both.nii.gz"
)

view = plotting.view_img(img, bg_img=img2, opacity=0.3)
view.open_in_browser()
