from finep_alzheimer.preproc.dsmri.main import dsmri_run


def validation_dsmri(
    src: str,
    pipe_settings: dict,
) -> None:
    output_path = pipe_settings["OUTPUT_VALIDATION_DIR"]

    result = dsmri_run(
        src,
        output_path=output_path,
    )

    filter_conditions = {
        "SNR1": (18, 97),
        "SNR2": (50, 160),
        "PSNR": (13, 16),
        "MEAN": (16, 50),
        "SNRF": (25, 28),
        "WQS": (70000, 160000),
        "Correlation": (0.86, 0.9),
    }

    for column, (min_val, max_val) in filter_conditions.items():
        res = (
            float(result[column]) > min_val and float(result[column]) < max_val
        )
        if res is False:
            raise ValueError(
                (
                    f"{column} is outside the thresholds min: {min_val} "
                    f"and max: {max_val}"
                )
            )
