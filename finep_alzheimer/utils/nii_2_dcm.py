from pathlib import Path # pathlib for easy path handling
import pydicom # pydicom to handle dicom files
import dicom2nifti # to convert DICOM files to the NIftI format

# Diretório com os arquivos dicom
head_mri_dicom = Path("/home/enacom/Downloads/orig-nunii")
#Diretório pra salvar o arquivo nifti convertido que vai chamar 1_postprocessing.nii.gz
dicom2nifti.convert_directory(head_mri_dicom, "/home/enacom/Downloads/dcm_to_nifti")
