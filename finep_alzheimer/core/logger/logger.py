import logging

import numpy as np
import SimpleITK as sitk


def summarize_numpy_array(arr):
    """
    Generates a summary of a numpy array, including its shape and values.

    Parameters
    ----------
    arr : np.ndarray
        The numpy array to summarize.

    Returns
    -------
    str
        A string summary of the array, including its shape and values.

    Notes
    -----
    If the array is 3-dimensional, only the shape is included in the summary.
    For arrays with other dimensions, the shape and values are included in the
    summary. Values are represented with a precision of 2 decimal places and
    a maximum line width of 80 characters.
    """
    if arr.ndim == 3:
        summary = f"Array shape: {arr.shape}"
    else:
        summary = f"Array shape: {arr.shape}, Values: {np.array2string(arr, precision=2, max_line_width=80)}"
    return summary


def setup_logger(filename=None):
    """
    Set up logging configuration.

    Parameters
    ----------
    filename : str, optional
        The name of the file to which log messages will be written. If None,
        log messages will only be displayed on the console.

    Returns
    -------
    None

    Notes
    -----
    Configures logging with the specified format, date format, and log level.
    If a filename is provided, log messages will also be written to the specified file.
    """
    logging.basicConfig(
        format="[%(asctime)s %(name)s %(levelname)s]: %(message)s",
        datefmt="%y/%m/%d-%H:%M:%S",
        level=logging.DEBUG,
        filename=filename,
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "[%(asctime)s %(name)s %(levelname)s]: %(message)s"
    )
    console_handler.setFormatter(formatter)
    logging.getLogger("").addHandler(console_handler)


def logger_call(log_level=logging.DEBUG):
    """
    Decorator for logging function calls and their return values.

    Parameters
    ----------
    log_level : int, optional
        Logging level to use. Defaults to logging.DEBUG.

    Returns
    -------
    callable
        Decorator function.

    Notes
    -----
    This decorator logs the function name, its arguments, and return value.
    If an exception occurs during function execution, it logs the exception.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            # Modify parameters for logging if they are numpy ndarrays or SimpleITK Images
            args_str = [
                (
                    "Numpy ndarray"
                    if isinstance(arg, np.ndarray)
                    else (
                        "SimpleITK Image"
                        if isinstance(arg, sitk.Image)
                        else arg
                    )
                )
                for arg in args
            ]
            kwargs_str = {
                key: (
                    "Numpy ndarray"
                    if isinstance(value, np.ndarray)
                    else (
                        "SimpleITK Image"
                        if isinstance(value, sitk.Image)
                        else value
                    )
                )
                for key, value in kwargs.items()
            }

            # Summarize numpy arrays in log messages
            args_str = [
                (
                    summarize_numpy_array(arg)
                    if isinstance(arg, np.ndarray)
                    else arg
                )
                for arg in args_str
            ]
            kwargs_str = {
                key: (
                    summarize_numpy_array(value)
                    if isinstance(value, np.ndarray)
                    else value
                )
                for key, value in kwargs_str.items()
            }

            logging.log(
                log_level,
                f"Calling function: '{func.__name__}({args_str}, {kwargs_str})'",
            )
            try:
                result = func(*args, **kwargs)
            except Exception as e:
                logging.log(
                    level=logging.CRITICAL,
                    msg=f"Function '{func.__name__}' {type(e)}:\n\t{e}",
                )
            else:
                # Summarize numpy array in the returned result
                result_summary = (
                    summarize_numpy_array(result)
                    if isinstance(result, np.ndarray)
                    else result
                )
                logging.log(
                    log_level,
                    f"Function '{func.__name__}' returned:\n\t{result_summary}",
                )
                return result

        return wrapper

    return decorator
