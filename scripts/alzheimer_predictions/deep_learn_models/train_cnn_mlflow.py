import logging
import os
from itertools import product

import joblib
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

pd.set_option("display.max_rows", None)
tf.random.set_seed(42)
np.random.seed(42)


def get_metrics(
    y_test: pd.DataFrame | np.ndarray,
    y_pred: pd.DataFrame | np.ndarray,
    threshold=0.5,
) -> dict:
    """
    Compute classification metrics based on true and predicted values.

    Parameters
    ----------
    y_test : pd.DataFrame or np.ndarray
        The true labels.
    y_pred : pd.DataFrame or np.ndarray
        The predicted probabilities or labels.
    threshold : float, optional
        The threshold to convert predicted probabilities to binary labels,
        by default 0.5.

    Returns
    -------
    dict
        A dictionary containing the following metrics:
        - 'TN': True Negatives
        - 'FN': False Negatives
        - 'FP': False Positives
        - 'TP': True Positives
        - 'prec': Precision for class 1, rounded to 4 decimal places
        - 'f1': F1 score for class 1, rounded to 4 decimal places
        - 'recall': Recall for class 1, rounded to 4 decimal places

    Examples
    --------
    >>> y_test = np.array([0, 1, 0, 1])
    >>> y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    >>> get_metrics(y_test, y_pred, threshold=0.5)
    {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0, 'f1': 1.0, 'recall': 1.0}
    """
    predicted = np.array([0 if x <= threshold else 1 for x in y_pred])
    conf_mat = confusion_matrix(y_test, predicted)
    conf_mat = conf_mat.flatten()
    true_negative = conf_mat[0]
    false_negative = conf_mat[1]
    false_positive = conf_mat[2]
    true_positive = conf_mat[3]

    # Calculating metrics for class 1
    precision_1 = precision_score(y_test, predicted, pos_label=1)
    recall_1 = recall_score(y_test, predicted, pos_label=1)
    f1_score_1 = f1_score(y_test, predicted, pos_label=1)

    # Storing metrics in a dictionary
    metrics_dict = {
        "TN": true_negative,
        "FN": false_negative,
        "FP": false_positive,
        "TP": true_positive,
        "prec": round(precision_1, 4),
        "f1": round(f1_score_1, 4),
        "recall": round(recall_1, 4),
    }

    return metrics_dict


def center_point(
    y_test: pd.DataFrame | np.ndarray, y_pred: pd.DataFrame | np.ndarray
) -> dict:
    """
    Calculate metrics for classification and include a center threshold.

    Parameters
    ----------
    y_test : pd.DataFrame or np.ndarray
        The true labels.
    y_pred : pd.DataFrame or np.ndarray
        The predicted probabilities or labels.

    Returns
    -------
    dict
        A dictionary containing the following metrics:
        - 'TN': True Negatives
        - 'FN': False Negatives
        - 'FP': False Positives
        - 'TP': True Positives
        - 'prec': Precision for class 1, rounded to 4 decimal places
        - 'f1': F1 score for class 1, rounded to 4 decimal places
        - 'recall': Recall for class 1, rounded to 4 decimal places
        - 'center_treshold': The center threshold, always set to 0.5

    Examples
    --------
    >>> y_test = np.array([0, 1, 0, 1])
    >>> y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    >>> center_point(y_test, y_pred)
    {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0, 'f1': 1.0, 'recall': 1.0,
     'center_treshold': 0.5}
    """
    metrics = get_metrics(y_test=y_test, y_pred=y_pred)
    metrics["center_treshold"] = 0.5

    return metrics


def yuden_point(
    y_test: pd.DataFrame | np.ndarray, y_pred: pd.DataFrame | np.ndarray
) -> dict:
    """
    Calculate metrics for classification and determine the best threshold
    using Youden's J statistic.

    Parameters
    ----------
    y_test : pd.DataFrame or np.ndarray
        The true labels.
    y_pred : pd.DataFrame or np.ndarray
        The predicted probabilities or labels.

    Returns
    -------
    dict
        A dictionary containing the following metrics:
        - 'TN': True Negatives
        - 'FN': False Negatives
        - 'FP': False Positives
        - 'TP': True Positives
        - 'prec': Precision for class 1, rounded to 4 decimal places
        - 'f1': F1 score for class 1, rounded to 4 decimal places
        - 'recall': Recall for class 1, rounded to 4 decimal places
        - 'youden_treshold': The best threshold determined by Youden's J statistic

    Examples
    --------
    >>> y_test = np.array([0, 1, 0, 1])
    >>> y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    >>> yuden_point(y_test, y_pred)
    {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0, 'f1': 1.0, 'recall': 1.0,
     'youden_treshold': 0.5}
    """
    # calculate ROC curves
    fpr, tpr, thresholds = roc_curve(y_test, y_pred)
    # get the best threshold using Youden's J statistic
    J = tpr - fpr
    ix = np.argmax(J)
    best_thresh = thresholds[ix]

    metrics = get_metrics(y_test=y_test, y_pred=y_pred, threshold=best_thresh)
    metrics["youden_treshold"] = best_thresh

    return metrics


def f1_point(
    y_test: pd.DataFrame | np.ndarray, y_pred: pd.DataFrame | np.ndarray
) -> dict:
    """
    Calculate metrics for classification and determine the best threshold
    using the F1 score.

    Parameters
    ----------
    y_test : pd.DataFrame or np.ndarray
        The true labels.
    y_pred : pd.DataFrame or np.ndarray
        The predicted probabilities or labels.

    Returns
    -------
    dict
        A dictionary containing the following metrics:
        - 'TN': True Negatives
        - 'FN': False Negatives
        - 'FP': False Positives
        - 'TP': True Positives
        - 'prec': Precision for class 1, rounded to 4 decimal places
        - 'f1': F1 score for class 1, rounded to 4 decimal places
        - 'recall': Recall for class 1, rounded to 4 decimal places
        - 'f1_treshold': The best threshold determined by the F1 score

    Examples
    --------
    >>> y_test = np.array([0, 1, 0, 1])
    >>> y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    >>> f1_point(y_test, y_pred)
    {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0, 'f1': 1.0, 'recall': 1.0,
     'f1_treshold': 0.5}
    """
    # calculate PR curves
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred)
    # convert to f score
    fscore = (2 * precision * recall) / (precision + recall)
    # locate the index of the largest f score
    ix = np.argmax(fscore)
    best_thresh = thresholds[ix]

    metrics = get_metrics(y_test=y_test, y_pred=y_pred, threshold=best_thresh)
    metrics["f1_treshold"] = best_thresh

    return metrics


def calc_general_metrics(
    y_test: pd.DataFrame | np.ndarray, y_pred: pd.DataFrame | np.ndarray
) -> dict:
    """
    Calculate general classification metrics using different threshold
    determination methods.

    Parameters
    ----------
    y_test : pd.DataFrame or np.ndarray
        The true labels.
    y_pred : pd.DataFrame or np.ndarray
        The predicted probabilities or labels.

    Returns
    -------
    dict
        A dictionary containing the metrics calculated with different
        threshold methods:
        - 'center_point': Metrics with a fixed threshold of 0.5
        - 'youden_point': Metrics with the threshold determined by Youden's J statistic
        - 'f1_point': Metrics with the threshold determined by the F1 score

    Examples
    --------
    >>> y_test = np.array([0, 1, 0, 1])
    >>> y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    >>> calc_general_metrics(y_test, y_pred)
    {
        'center_point': {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0,
                         'f1': 1.0, 'recall': 1.0, 'center_treshold': 0.5},
        'youden_point': {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0,
                         'f1': 1.0, 'recall': 1.0, 'youden_treshold': 0.5},
        'f1_point': {'TN': 2, 'FN': 0, 'FP': 0, 'TP': 2, 'prec': 1.0,
                     'f1': 1.0, 'recall': 1.0, 'f1_treshold': 0.5}
    }
    """
    metrics_center_point = center_point(y_test, y_pred)
    metrics_yuden_point = yuden_point(y_test, y_pred)
    metrics_f1_point = f1_point(y_test, y_pred)

    all_metrics = {
        "center_point": metrics_center_point,
        "youden_point": metrics_yuden_point,
        "f1_point": metrics_f1_point,
    }

    return all_metrics


class TrainCNNModel:
    def __init__(self, config) -> None:
        self.config = config
        self.trained_model = None
        self.trained_scaler = None
        self.history_logs = None

    def load_df(self, path: str) -> pd.DataFrame:
        """
        Load a DataFrame from a CSV file, process the 'Age' column and remove
        rows with missing values in specific columns.

        Parameters
        ----------
        path : str
            The file path to the CSV file.

        Returns
        -------
        pd.DataFrame
            The processed DataFrame with the 'Age' column as integers and
            rows with missing values in 'hpcr_wm_right' and 'hpcr_wm_left'
            removed.

        Examples
        --------
        >>> loader = TrainCNNModel()
        >>> df = loader.load_df('data.csv')
        """
        df = pd.read_csv(path)
        df["Age"] = df["Age"].astype(int)
        df = df.dropna(
            subset=[
                "hpcr_wm_right",
                "hpcr_wm_left",
            ],
            axis=0,
        )

        return df

    def drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop specific columns from a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame from which columns will be dropped.

        Returns
        -------
        pd.DataFrame
            The DataFrame after dropping the specified columns.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> df = pd.DataFrame({
        ...     'Subject': [1, 2],
        ...     'Session': [1, 1],
        ...     'Data': [100, 200]
        ... })
        >>> df = processor.drop_columns(df)
        >>> df
           Data
        0   100
        1   200
        """
        DROP_COLUMNS = [
            "Subject",
            "Session",
        ]

        drop = df.drop(DROP_COLUMNS, axis=1)

        return drop

    def scaler(
        self, df: pd.DataFrame, scale: bool = False
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target variable from the DataFrame, optionally
        applying MinMax scaling to the features.

        Parameters
        ----------
        df : pd.DataFrame
            The input DataFrame containing the features and target variable.
        scale : bool, optional
            If True, apply MinMax scaling to the features, by default False.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            A tuple containing the features DataFrame and the target variable
            Series.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> df = pd.DataFrame({
        ...     'Age': [25, 30],
        ...     'BMI': [22, 25],
        ...     'AD': [0, 1]
        ... })
        >>> X, y = processor.scaler(df, scale=True)
        >>> X
           Age  BMI
        0  0.0  0.0
        1  1.0  1.0
        >>> y
        0    0
        1    1
        Name: AD, dtype: int64
        """
        X = df.drop("AD", axis=1)
        y = df["AD"]

        if scale:
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(X)
            self.trained_scaler = scaler
            X = pd.DataFrame(scaled, columns=X.columns)

        return X, y

    def split(self, X: pd.DataFrame, y: pd.DataFrame, value: float):
        """
        Split the dataset into training, validation, and test sets.

        Parameters
        ----------
        X : pd.DataFrame
            The features DataFrame.
        y : pd.DataFrame
            The target variable DataFrame.
        value : float
            The proportion of the dataset to include in the test set. The
            validation set will be half of the test set.

        Returns
        -------
        tuple
            A tuple containing the following DataFrames and Series:
            - X_train : pd.DataFrame
                The training features.
            - X_val : pd.DataFrame
                The validation features.
            - X_test : pd.DataFrame
                The test features.
            - y_train : pd.Series
                The training target.
            - y_val : pd.Series
                The validation target.
            - y_test : pd.Series
                The test target.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> X = pd.DataFrame({'Age': [25, 30, 35, 40], 'BMI': [22, 25, 28, 31]})
        >>> y = pd.Series([0, 1, 0, 1], name='AD')
        >>> X_train, X_val, X_test, y_train, y_val, y_test = processor.split(X, y, 0.5)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=value,
            random_state=42,
            stratify=y,
        )

        X_test, X_val, y_test, y_val = train_test_split(
            X_test,
            y_test,
            test_size=0.5,
            random_state=42,
            stratify=y_test,
        )

        self.X_test = X_test
        self.y_test = y_test

        return X_train, X_val, X_test, y_train, y_val, y_test

    def model(
        self,
        lr: float,
        epochs: int,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: pd.DataFrame,
        y_val: pd.DataFrame,
    ) -> tuple[keras.Sequential, list]:
        """
        Define and train a neural network model using Keras.

        Parameters
        ----------
        lr : float
            The learning rate for the optimizer.
        epochs : int
            The number of epochs for training.
        X_train : pd.DataFrame
            The training features DataFrame.
        y_train : pd.DataFrame
            The training target variable DataFrame.
        X_val : pd.DataFrame
            The validation features DataFrame.
        y_val : pd.DataFrame
            The validation target variable DataFrame.

        Returns
        -------
        tuple[keras.Sequential, list]
            A tuple containing the trained model and the initial weights of
            the model.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
        >>> model, initial_weights = processor.model(lr=0.001, epochs=10, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
        """
        model = keras.Sequential(
            [
                keras.layers.Dense(
                    units=64, activation="relu", input_shape=(X_train.shape[-1],)
                ),
                # randomly delete 30% of the input units below
                keras.layers.Dropout(0.3),
                keras.layers.Dense(units=64, activation="relu"),
                # the output layer, with a single neuron
                keras.layers.Dense(units=1, activation="sigmoid"),
            ]
        )

        # save the initial weights for later
        initial_weights = model.get_weights()

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="binary_crossentropy",
            metrics=[keras.metrics.AUC()],
        )

        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=64,
            validation_data=(X_val, y_val),
            verbose=0,
        )
        self.history_logs = pd.DataFrame(history.history)

        self.trained_model = model

        return model, initial_weights

    def predict_validation(
        self, model: keras.Sequential, X_val: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Make predictions on the validation set using a trained model.

        Parameters
        ----------
        model : keras.Sequential
            The trained neural network model.
        X_val : pd.DataFrame
            The validation features DataFrame.

        Returns
        -------
        pd.DataFrame
            The predictions made by the model on the validation set.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> predictions = processor.predict_validation(model, X_val)
        """
        predict = model.predict(X_val)

        return predict

    def predict(self, X: pd.DataFrame, normalize: bool = True) -> tf.Tensor:
        """
        Make predictions using a trained model.

        Parameters
        ----------
        X : pd.DataFrame
            The features DataFrame for which predictions will be made.
        normalize : bool, optional
            If True, normalize the features using the trained scaler, by
            default True.

        Returns
        -------
        tf.Tensor
            The predictions made by the trained model.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> predictions = processor.predict(X)
        """
        X_norm = self.trained_scaler.transform(X) if normalize else X
        predict = self.trained_model.predict(X_norm)

        return tf.squeeze(predict)

    def train(self) -> dict:
        """
        Train a neural network model based on the provided configuration.

        Returns
        -------
        dict
            A dictionary containing the evaluation metrics of the trained model.

        Examples
        --------
        >>> processor = TrainCNNModel()
        >>> metrics = processor.train()
        """
        config = self.config
        df = self.load_df(path=config["dataset"]["path"])
        df = self.drop_columns(df=df)
        X, y = self.scaler(df=df, scale=False)

        if config["dataset"]["test_dataset"] is None:
            X_train, X_val, X_test, y_train, y_val, y_test = self.split(
                X=X, y=y, value=config["dataset"]["test_split"]
            )
        else:
            X_train, y_train = X, y

            test = self.load_df(path=config["dataset"]["test_dataset"])
            test = self.drop_columns(df=test)
            _X, _y = self.scaler(df=test, scale=False)
            X_test, X_val, y_test, y_val = train_test_split(
                _X,
                _y,
                test_size=0.5,
                random_state=42,
                stratify=_y,
            )

        model, initial_weights = self.model(
            lr=config["params"]["learning_rate"],
            epochs=config["params"]["num_epochs"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )
        predict = self.predict_validation(model=model, X_val=X_test)

        metrics = calc_general_metrics(
            y_test=y_test,
            y_pred=tf.squeeze(predict),
        )

        return metrics


if __name__ == "__main__":
    datasets = [
        "/home/andre/gitworkspace/ENACOM/FINEP/FINEP-Model/data/processed/dataset_hani_train_cnn.csv"
    ]
    datasets_test = [
        "/home/andre/gitworkspace/ENACOM/FINEP/FINEP-Model/data/processed/dataset_hani_test_cnn.csv"
    ]
    test_splits = [0.3]
    learning_rate = [0.01, 0.001, 0.0001]
    num_epochs = [n for n in range(10, 501, 10)]

    BASE_MODEL_PATH = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/MODELS_hani_dataset_v10"
    )

    os.makedirs(BASE_MODEL_PATH, exist_ok=True)

    mlflow.set_experiment(
        "Final Two layers CNN - v10 (Hani dataset no subject duplicates on train and test)"
    )

    i = 0
    for dataset, test_d, t_split, lr, n_epochs in product(
        datasets, datasets_test, test_splits, learning_rate, num_epochs
    ):
        with mlflow.start_run():
            params = {
                "dataset": {
                    "path": dataset,
                    "test_dataset": test_d,
                    "test_split": t_split,
                },
                "params": {
                    "learning_rate": lr,
                    "num_epochs": n_epochs,
                },
                "output": {
                    "path": os.path.join(
                        BASE_MODEL_PATH, f"model_{i}", "model_cnn.keras"
                    ),
                },
            }

            mlflow.log_params(params)

            model = TrainCNNModel(config=params)

            metrics = model.train()

            for key, value in metrics.items():
                k = key.split("_")[0]
                for inside_key, inside_value in value.items():
                    mlflow.log_metric(f"{key}_{inside_key}", inside_value)

            os.makedirs(
                name=os.path.join(BASE_MODEL_PATH, f"model_{i}"),
                exist_ok=True,
            )
            model.trained_model.save(params["output"]["path"])
            model.history_logs.to_csv(
                os.path.join(BASE_MODEL_PATH, f"model_{i}", "history_logs.csv"),
                index=False,
            )

        i += 1
