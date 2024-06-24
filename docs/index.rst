.. Finep Alzheimer documentation master file, created by
   sphinx-quickstart on Tue May 21 16:50:17 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to Finep Alzheimer's Documentation!
===========================================

Finep Alzheimer is a sophisticated pipeline designed for the processing and analysis of T1-weighted MRI images in NIfTI format. This project aims to assist in the detection and analysis of Alzheimer's disease through advanced imaging techniques and machine learning algorithms.

Pipeline Overview
=================

The Finep Alzheimer pipeline comprises several stages, each designed to prepare and analyze MRI images for valuable insights into brain structure and pathology:

1. **Conformation**:
   - Images are resized to a voxel size of (1, 1, 1) and a global image dimension of (256, 256, 256).

2. **Validation**:
   - Quality validation of images using a custom-modified fork of the DSMRI tool.

3. **FastSurfer Processing**:
   - Utilizes FastSurfer to map brain regions into different Regions of Interest (ROIs).
   - Computes voxel counts and other relevant metrics for each ROI.

4. **Additional ROIs Generation**:
   - Generates extra ROIs for the choroid fissure and eyeball in both hemispheres using U-Net deep learning models.

5. **White Matter Information Extraction**:
   - Extracts white matter data specifically from the Hippocampus Region (HPCR).

6. **Volume Calculation**:
   - Calculates volumes for regions not covered by FastSurfer.
   - Records all data into a CSV file.

7. **Machine Learning Prediction**:
   - Employs a machine learning model to predict the presence of Alzheimer's disease.
   - Adds a binary indicator (1 for Alzheimer's, 0 for no Alzheimer's) to the CSV file.

8. **Linear Dimension Survey**:
   - Conducts a linear dimension survey for each slice of the choroid fissure.
   - Returns collected data as a dictionary, along with other collected metrics.

Getting Started
===============

To get started with the Finep Alzheimer pipeline, ensure you have the following prerequisites installed:
- Python 3.10 or 3.11
- Poetry
- Docker

Installation
------------

Create virtual environment:
```shell
poetry shell
```

Install dependencies:
```shell
poetry install
```

The last dependencie, fix a Pytorch bug. Install with pip (remember is crucial that the poetry venv is activated)
```shell
pip3 install "transformers[torch]"
```

Usage
-----




.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   user_guide
   developer_guide
   api_reference

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
