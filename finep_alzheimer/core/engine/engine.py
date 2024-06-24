import logging
import multiprocessing
import threading


class Engine:
    """
    Class representing an engine for executing functions with thread or process
    safety and logging.

    Attributes
    ----------
    stored_result : tuple or Any
        Stored result of the executed function.
    lock : threading.Lock
        Lock for ensuring thread safety.
    logger : logging.Logger
        Logger object for logging function executions.
    pipeline_settings : dict
        Settings for the pipeline.
    raw_affine : None or np.ndarray
        Raw affine transformation matrix.
    raw_header : None or Any
        Raw header information.
    affine : None or np.ndarray
        Affine transformation matrix.
    header : None or Any
        Header information.

    Methods
    -------
    _setup_logger()
        Sets up the logger for logging function executions.
    _execute_function(func, kwargs)
        Executes the given function with the provided keyword arguments.
    execute(func, process_settings, use_multithreading=False,
            use_multiprocessing=False)
        Executes the given function with process settings.
    """

    def __init__(
        self,
        pipeline_settings: dict,
        header=None,
    ):
        """
        Initializes the Engine.

        Parameters
        ----------
        pipeline_settings : dict
            Settings for the pipeline.
        header : Any, optional
            Header information. Defaults to None.
        """
        self.stored_result = (None, None)
        self.lock = threading.Lock()  # For thread-safety
        self.logger = self._setup_logger()
        self.pipeline_settings = pipeline_settings
        self.raw_affine = None
        self.raw_header = header
        self.affine = None
        self.header = None

    def _setup_logger(self):
        """
        Sets up the logger for logging function executions.

        Returns
        -------
        logging.Logger
            Logger object.
        """
        logger = logging.getLogger("FunctionEngine")
        logger.setLevel(logging.DEBUG)

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        return logger

    def _execute_function(self, func, kwargs):
        """
        Executes the given function with the provided keyword arguments.

        Parameters
        ----------
        func : callable
            Function to execute.
        kwargs : dict
            Keyword arguments for the function.
        """
        with self.lock:
            result = func(self, **kwargs)

            self.stored_result = result

            if isinstance(result, tuple):
                self.logger.info(
                    (
                        f"Function executed: {func.__name__}, "
                        "Result: tuple of "
                        f"{', '.join(type(r).__name__ for r in result)}"
                    )
                )
            else:
                shape_info = getattr(result, "shape", "unknown")
                self.logger.info(
                    (
                        f"Function executed: {func.__name__}, "
                        f"Result: {type(result).__name__} with shape "
                        f"{shape_info}"
                    )
                )

    def execute(
        self,
        func: callable,
        process_settings: dict,
        use_multithreading: bool = False,
        use_multiprocessing: bool = False,
    ):
        """
        Executes the given function with process settings.

        Parameters
        ----------
        func : callable
            Function to execute.
        process_settings : dict
            Settings for the process.
        use_multithreading : bool, optional
            Flag indicating whether to use multithreading. Defaults to False.
        use_multiprocessing : bool, optional
            Flag indicating whether to use multiprocessing. Defaults to False.

        Returns
        -------
        tuple or Any
            Result of the executed function.
        """
        if use_multithreading:
            thread = threading.Thread(
                target=self._execute_function, args=(func, process_settings)
            )
            thread.start()
            thread.join()
        elif use_multiprocessing:
            process = multiprocessing.Process(
                target=self._execute_function, args=(func, process_settings)
            )
            process.start()
            process.join()
        else:
            self._execute_function(func, process_settings)

        return self.stored_result
