# Change Log

All notable changes to this Alzheimer prediction model will be documented in this file. This complains the files `predict_model:latest.joblib` and `fit_order:latest.pkl` and older versions. The mentioned files can be found at the relative path `models/ad_predictor`.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [Latest - 1.0.0] - 2024-07-03

A feature selection was made resulting on better metrics to the model and improved complexity reduction to the model.

### Changed

- `predict_model` - Model modifications:
  - Metrics:
    - Recall=0.9019608
    - Precision=0.8070175
    - Youden=0.46908028523923434
  - Model:
    ```python
    ExtraTreesClassifier(
    	max_depth=4,
    	max_features="log2",
    	n_estimators=50,
    	random_state=42,
    )
    ```
- `fit_order:latest.pkl` - Now contains the values:
  ```
  [
  	'Left-Hippocampus',
  	'ctx-lh-middletemporal',
  	'ctx-rh-parstriangularis',
  	'Left-Lateral-Ventricle',
  	'Right_choroid_volume',
  	'Left-Caudate',
  	'Right-Caudate',
  ]
  ```

## [0.1.0] - 2024-05-24

The model below is the best SCV model obtained to predict AD cases, considering the features amount and used parameters.

### Added

### Changed

- `predict_model` - Model modifications:
  - Metrics:
    - Recall=0.84
    - Precision=0.6
    - Youden=0.41
  - Model:
    ```python
    SVC(
    	C=0.1,
    	gamma=0.1,
    	kernel="rbf",
    	probability=True,
    	random_state=42,
    	class_weight="balanced",
    )
    ```
- `fit_order:latest.pkl` - Now contains the values:
  ```
  [
  	"Left-Inf-Lat-Vent",
  	"Right-Inf-Lat-Vent",
  	"WM-hypointensities",
  	"Left-Lateral-Ventricle",
  	"Right-Lateral-Ventricle",
  	"Left_choroid_volume",
  	"Right_choroid_volume",
  	"3rd-Ventricle",
  	"hpcr_wm_right",
  	"hpcr_wm_left",
  ]
  ```
