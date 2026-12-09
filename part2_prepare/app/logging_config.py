"""Логирование в консоль и в файл."""
import logging
from pathlib import Path

CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
THREAD_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"
FILE_FORMAT = ("%(asctime)s %(levelname)-7s [%(threadName)s] "
               "%(name)s: %(message)s")


def setup_logging(level="INFO", log_dir="logs", file_name="part2.log",
                  show_threads=False):
    """Настраивает вывод логов в консоль и файл, возвращает путь к файлу."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = log_path / file_name

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()
    root_logger.setLevel(level)

    console_handler = logging.StreamHandler()
    console_format = THREAD_FORMAT if show_threads else CONSOLE_FORMAT
    console_handler.setFormatter(
        logging.Formatter(console_format, datefmt="%H:%M:%S")
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT))

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return log_file
