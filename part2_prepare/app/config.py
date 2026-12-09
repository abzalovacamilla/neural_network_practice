import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULTS = {
    "DATA_PATH": "data/input",
    "OUTPUT_DIR": "data/output",
    "LOG_LEVEL": "INFO",
    "LOG_DIR": "logs",
    "IMAGE_SIZE": "32",
    "IMAGE_MODE": "RGB",
    "PREPARE_EXTENSIONS": "png,jpg,jpeg",
}

IMAGE_MODES = ("RGB", "L")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ConfigError(Exception):
    """Настройка задана неверно."""


@dataclass
class Settings:
    """Итоговые настройки приложения."""

    data_path: Path
    output_dir: Path
    log_level: str
    log_dir: Path
    image_size: int
    image_mode: str
    extensions: tuple


def read_setting(name, cli_value=None):
    """Возвращает (значение, источник): 'cli', 'env' или 'default'."""
    if cli_value is not None:
        return str(cli_value), "cli"
    env_value = os.getenv(name)
    if env_value:
        return env_value, "env"
    return DEFAULTS[name], "default"


def parse_extensions(text):
    """Превращает 'png, .JPG' в ('.png', '.jpg')."""
    parts = text.replace(",", " ").split()
    extensions = tuple(
        "." + part.lower().lstrip(".") for part in parts if part.strip(".")
    )
    if not extensions:
        raise ConfigError("не указано ни одного расширения файлов")
    return extensions


def load_settings(cli_args=None):
    """Собирает настройки и возвращает (Settings, словарь источников)."""
    load_dotenv(override=False)

    def cli(attribute):
        return getattr(cli_args, attribute, None) if cli_args else None

    names = {
        "DATA_PATH": cli("path"),
        "OUTPUT_DIR": cli("output_dir"),
        "LOG_LEVEL": cli("log_level"),
        "LOG_DIR": cli("log_dir"),
        "IMAGE_SIZE": cli("size"),
        "IMAGE_MODE": cli("mode"),
        "PREPARE_EXTENSIONS": cli("ext"),
    }
    values = {}
    sources = {}
    for name, cli_value in names.items():
        values[name], sources[name] = read_setting(name, cli_value)

    log_level = values["LOG_LEVEL"].upper()
    if log_level not in LOG_LEVELS:
        raise ConfigError(
            f"LOG_LEVEL должен быть одним из: {', '.join(LOG_LEVELS)}"
        )
    try:
        image_size = int(values["IMAGE_SIZE"])
    except ValueError as error:
        raise ConfigError("IMAGE_SIZE должен быть целым числом") from error
    if not 4 <= image_size <= 1024:
        raise ConfigError("IMAGE_SIZE должен быть от 4 до 1024")
    image_mode = values["IMAGE_MODE"].upper()
    if image_mode not in IMAGE_MODES:
        raise ConfigError(
            f"IMAGE_MODE должен быть одним из: {', '.join(IMAGE_MODES)}"
        )

    settings = Settings(
        data_path=Path(values["DATA_PATH"]),
        output_dir=Path(values["OUTPUT_DIR"]),
        log_level=log_level,
        log_dir=Path(values["LOG_DIR"]),
        image_size=image_size,
        image_mode=image_mode,
        extensions=parse_extensions(values["PREPARE_EXTENSIONS"]),
    )
    return settings, sources


def describe_settings(settings, sources):
    """Возвращает строки вида 'ИМЯ = значение (источник)'."""
    rows = [
        ("DATA_PATH", settings.data_path),
        ("OUTPUT_DIR", settings.output_dir),
        ("LOG_LEVEL", settings.log_level),
        ("LOG_DIR", settings.log_dir),
        ("IMAGE_SIZE", settings.image_size),
        ("IMAGE_MODE", settings.image_mode),
        ("PREPARE_EXTENSIONS", ",".join(settings.extensions)),
    ]
    return [f"{name} = {value} ({sources[name]})" for name, value in rows]
