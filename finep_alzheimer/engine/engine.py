import logging
import multiprocessing
import threading
from copy import deepcopy


class Engine:
    def __init__(
        self,
        pipeline_settings: dict,
    ):
        self.stored_result = (None, None)
        self.lock = threading.Lock()  # For thread-safety
        self.logger = self._setup_logger()
        self.pipeline_settings = pipeline_settings
        self.affine = None

    def _setup_logger(self):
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
        with self.lock:
            result = func(
                deepcopy(self.stored_result),
                pipeline_settings=self.pipeline_settings,
                AFFINE=self.affine,
                **kwargs,
            )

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
