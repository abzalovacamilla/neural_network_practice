"""Точка входа части 2: команды prepare и doctor (argparse)."""
import argparse
import logging
import sys

from .config import (IMAGE_MODES, LOG_LEVELS, ConfigError,
                     describe_settings, load_settings)
from .doctor import format_results, run_doctor
from .logging_config import setup_logging
from .scanner import ScanError, detect_kind, prepare_dataset

logger = logging.getLogger("part2")


def build_parser():
    """Создаёт парсер аргументов с подкомандами prepare и doctor."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log-level", choices=LOG_LEVELS,
                        help="уровень логирования (иначе LOG_LEVEL)")
    common.add_argument("--log-dir",
                        help="папка для лог-файла (иначе LOG_DIR)")

    parser = argparse.ArgumentParser(
        prog="python -m part2_prepare.app.cli",
        description="Подготовка данных для нейросети и проверка "
                    "окружения.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", parents=[common],
        help="собрать файлы из папки в один массив .npy",
    )
    prepare.add_argument("--path",
                         help="папка с данными (иначе DATA_PATH)")
    prepare.add_argument("--ext",
                         help="расширения через запятую, например "
                              "png,jpg или csv")
    prepare.add_argument("--output",
                         help="итоговый файл .npy (иначе "
                              "OUTPUT_DIR/<тип>_dataset.npy)")
    prepare.add_argument("--size", type=int,
                         help="сторона изображения в пикселях "
                              "(иначе IMAGE_SIZE)")
    prepare.add_argument("--mode", choices=IMAGE_MODES,
                         help="RGB — цветные, L — оттенки серого")

    commands.add_parser("doctor", parents=[common],
                        help="проверить окружение")
    return parser


def command_prepare(args, settings):
    """Выполняет prepare и печатает статистику, возвращает код 0."""
    kind = detect_kind(settings.extensions)
    output_path = args.output or (settings.output_dir
                                  / f"{kind}_dataset.npy")
    logger.info("Старт prepare: папка=%s, расширения=%s, файл=%s",
                settings.data_path, ",".join(settings.extensions),
                output_path)
    stats = prepare_dataset(
        settings.data_path, settings.extensions, output_path,
        size=settings.image_size, mode=settings.image_mode,
    )
    print(stats.format_report())
    logger.info("prepare завершена за %.2f с", stats.elapsed_seconds)
    return 0


def command_doctor(settings, sources):
    """Выполняет doctor, возвращает 0 без ошибок или 1 при ошибках."""
    results = run_doctor(settings)
    print(format_results(results))
    print("Настройки (источник: cli — аргумент, env — окружение/.env, "
          "default — по умолчанию):")
    for line in describe_settings(settings, sources):
        print(f"  {line}")
    failed = [result for result in results if result.status == "FAIL"]
    for result in failed:
        logger.error("Проверка не пройдена: %s — %s",
                     result.name, result.details)
    return 1 if failed else 0


def main(argv=None):
    """Разбирает аргументы, настраивает логи и запускает команду."""
    args = build_parser().parse_args(argv)
    try:
        settings, sources = load_settings(args)
    except ConfigError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2
    log_file = setup_logging(settings.log_level, settings.log_dir)
    logger.info("Команда: %s, лог-файл: %s", args.command, log_file)
    for line in describe_settings(settings, sources):
        logger.debug("Настройка %s", line)
    try:
        if args.command == "prepare":
            return command_prepare(args, settings)
        return command_doctor(settings, sources)
    except ScanError as error:
        logger.error("Ошибка: %s", error)
        return 1
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")
        return 130


if __name__ == "__main__":
    sys.exit(main())
