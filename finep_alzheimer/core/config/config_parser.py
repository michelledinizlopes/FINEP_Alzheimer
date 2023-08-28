import logging
import os
from configparser import ConfigParser

from finep_alzheimer.utils import get_project_root

primitives = {
    "True": True,
    "On": True,
    "Ok": True,
    "False": False,
    "Off": False,
    "None": None,
}


def validate_primitives(value):
    if value.strip().title() not in primitives:
        if "lambda" in value.split(" ")[0]:
            try:
                return eval(value)
            except Exception as e:
                logging.critical(f"The lambda function raised the error: {e}")
                raise
        else:
            if "|" in value:
                return value.replace(" ", "").split("|")
            try:
                if isinstance(eval(value), dict):
                    return eval(value)
            except Exception as e:
                if isinstance(e, NameError):
                    return value
                else:
                    logging.critical(e)
        return value

    else:
        return primitives.get(value.strip().title())


def config_to_dict(config: ConfigParser) -> dict:
    conf = dict(config)
    sections = [key.lower() for i, key in enumerate(conf.keys()) if i > 0]
    dict_config = {}
    for sec in sections:
        conf = config[sec]
        dict_config[sec] = dict(
            zip(
                map(lambda k: k.upper(), list(conf.keys())),
                list(map(validate_primitives, conf.values())),
            )
        )

    return dict_config


def load_config(conf_file: str = "") -> dict:
    config = ConfigParser()
    settings_file = os.path.join(get_project_root(), "settings.ini")
    config.read(conf_file or settings_file)
    conf = config_to_dict(config=config)

    return conf


if __name__ == "__main__":
    print(load_config())
