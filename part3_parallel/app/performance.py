"""Точка входа части 3: сравнение режимов и performance_report.json."""
import argparse
import json
import logging
import multiprocessing
import os
import platform
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from part2_prepare.app.config import ConfigError, parse_extensions
from part2_prepare.app.logging_config import setup_logging
from part2_prepare.app.scanner import ScanError, save_array

from .augment import save_preview
from .producer_consumer import ParallelPipeline, run_sequential

logger = logging.getLogger("part3")


def build_parser():
    """Создаёт парсер аргументов; значения по умолчанию — из окружения."""
    data_path = Path(os.getenv("DATA_PATH", "data/input"))
    output_dir = Path(os.getenv("OUTPUT_DIR", "data/output"))
    parser = argparse.ArgumentParser(
        prog="python -m part3_parallel.app.performance",
        description="Многопоточное чтение и многопроцессорная "
                    "аугментация изображений.",
    )
    parser.add_argument("--path", default=str(
        data_path / os.getenv("AUGMENT_SUBDIR", "part3/images")),
        help="папка с изображениями")
    parser.add_argument("--ext",
                        default=os.getenv("PREPARE_EXTENSIONS",
                                          "png,jpg,jpeg"),
                        help="расширения через запятую")
    parser.add_argument("--size", type=int,
                        default=int(os.getenv("AUGMENT_SIZE", "128")),
                        help="сторона изображения (по умолчанию 128)")
    parser.add_argument("--variants", type=int,
                        default=int(os.getenv("AUGMENT_VARIANTS", "8")),
                        help="вариантов на одно изображение")
    parser.add_argument("--threads", type=int,
                        default=int(os.getenv("NUM_THREADS", "4")),
                        help="потоков-потребителей для чтения")
    parser.add_argument("--processes", type=int,
                        default=int(os.getenv("NUM_PROCESSES",
                                              str(os.cpu_count() or 2))),
                        help="процессов в пуле аугментации")
    parser.add_argument("--seed", type=int,
                        default=int(os.getenv("RANDOM_SEED", "42")))
    parser.add_argument("--output",
                        default=str(output_dir / "augmented_dataset.npy"),
                        help="файл для итогового массива")
    parser.add_argument("--report",
                        default=os.getenv(
                            "REPORT_PATH",
                            "part3_parallel/performance_report.json"),
                        help="файл отчёта о производительности")
    parser.add_argument("--log-level",
                        default=os.getenv("LOG_LEVEL", "INFO").upper(),
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    return parser


def validate(args):
    """Проверяет числовые параметры и возвращает кортеж расширений."""
    if args.size < 8 or args.variants < 1:
        raise ConfigError("--size должен быть от 8, --variants от 1")
    if args.threads < 1 or args.processes < 1:
        raise ConfigError("--threads и --processes должны быть от 1")
    return parse_extensions(args.ext)


def check_clean_shutdown():
    """Проверяет, что не осталось дочерних процессов и лишних потоков."""
    children = multiprocessing.active_children()
    extra_threads = [thread.name for thread in threading.enumerate()
                     if thread is not threading.main_thread()]
    logger.info("Активных дочерних процессов: %d, лишних потоков: %d",
                len(children), len(extra_threads))
    return not children and not extra_threads


def build_report(args, runs, identical, clean, output_path, shape):
    """Собирает словарь отчёта для performance_report.json."""
    baseline = runs["sequential"].seconds
    report_runs = {}
    for name, run in runs.items():
        item = run.summary()
        item["speedup"] = round(baseline / run.seconds, 2)
        report_runs[name] = item
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "system": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "parameters": {
            "path": args.path,
            "image_size": args.size,
            "variants_per_image": args.variants,
            "consumer_threads": args.threads,
            "pool_workers": args.processes,
        },
        "runs": report_runs,
        "results_identical": identical,
        "clean_shutdown": clean,
        "output": {"path": str(output_path), "shape": list(shape)},
    }


def print_summary(runs):
    """Печатает таблицу сравнения времени."""
    baseline = runs["sequential"].seconds
    titles = {"sequential": "Последовательно (1 поток)",
              "threads": "Потоки (ThreadPool)",
              "processes": "Процессы (Pool)"}
    print("=============== Сравнение времени ===============")
    for name, run in runs.items():
        print(f"{titles[name]:<27} {run.seconds:>7.2f} с   "
              f"ускорение x{baseline / run.seconds:.2f}")
    print("=================================================")


def main(argv=None):
    """Запускает три режима, сравнивает и сохраняет отчёт."""
    load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        extensions = validate(args)
    except ConfigError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2
    log_file = setup_logging(args.log_level, args.log_dir, "part3.log",
                             show_threads=True)
    logger.info("Лог-файл: %s, CPU: %s, потоков: %d, воркеров: %d",
                log_file, os.cpu_count(), args.threads, args.processes)
    common = (Path(args.path), extensions, args.size, "RGB",
              args.variants, args.seed)
    identical = True
    try:
        logger.info("=== Режим 1: последовательная обработка ===")
        runs = {"sequential": run_sequential(*common)}
        for pool_kind in ("thread", "process"):
            logger.info("=== Режим %s: конвейер, пул %s ===",
                        2 if pool_kind == "thread" else 3, pool_kind)
            pipeline = ParallelPipeline(*common, num_threads=args.threads,
                                        num_workers=args.processes,
                                        pool_kind=pool_kind)
            result = pipeline.run()
            identical = identical and np.array_equal(
                result.data, runs["sequential"].data
            )
            if result.mode == "threads":
                result.data = None
            runs[result.mode] = result
    except ScanError as error:
        logger.error("Ошибка: %s", error)
        return 1
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")
        return 130

    clean = check_clean_shutdown()
    final = runs["processes"]
    Path(args.output).unlink(missing_ok=True)
    output_path = save_array(final.data, args.output)
    if final.labels is not None:
        np.save(output_path.with_name(output_path.stem + "_labels.npy"),
                final.labels)
    preview_path = save_preview(final.data[:args.variants],
                                output_path.with_name("augment_preview.png"))

    report = build_report(args, runs, identical, clean, output_path,
                          final.data.shape)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)

    print_summary(runs)
    print(f"Результаты всех режимов совпадают: "
          f"{'да' if identical else 'нет'}")
    print(f"Корректное завершение (нет зависших процессов и потоков): "
          f"{'да' if clean else 'нет'}")
    print(f"Итоговый массив: {final.data.shape} -> {output_path}")
    print(f"Пример аугментации: {preview_path}")
    print(f"Отчёт: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
