"""Конвейер producer-consumer: потоки читают, пул аугментирует."""
import logging
import multiprocessing
import multiprocessing.pool
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from part2_prepare.app.scanner import (FileLoadError, ScanError, class_of,
                                       find_files, load_image)

from .augment import augment_image

SENTINEL = None
PROGRESS_EVERY = 10

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Результат одного запуска: данные, метки и статистика."""

    mode: str
    data: np.ndarray = None
    labels: np.ndarray = None
    classes: list = field(default_factory=list)
    files_found: int = 0
    files_loaded: int = 0
    files_failed: int = 0
    seconds: float = 0.0
    augmented_images: int = 0
    worker_pids: list = field(default_factory=list)

    def summary(self):
        """Возвращает краткую статистику в виде словаря для JSON."""
        return {
            "seconds": round(self.seconds, 3),
            "files_found": self.files_found,
            "files_loaded": self.files_loaded,
            "files_failed": self.files_failed,
            "augmented_images": self.augmented_images,
            "worker_pids": self.worker_pids,
        }


def build_labels(paths, root, variants):
    """Возвращает метки (повторённые variants раз) и список классов."""
    names = [class_of(path, root) for path in paths]
    if not all(names):
        return None, []
    classes = sorted(set(names))
    labels = np.repeat([classes.index(name) for name in names], variants)
    return labels, classes


def run_sequential(root, extensions, size, mode, variants, seed):
    """Читает и аугментирует все файлы по очереди в одном потоке."""
    start = time.perf_counter()
    result = RunResult(mode="sequential")
    augmented = []
    used_paths = []
    for index, path in enumerate(find_files(root, extensions)):
        result.files_found += 1
        try:
            image, _ = load_image(path, size, mode)
        except FileLoadError as error:
            result.files_failed += 1
            logger.warning("Пропущен файл: %s", error)
            continue
        result.files_loaded += 1
        _, variants_array, _ = augment_image(index, image, variants, seed)
        augmented.append(variants_array)
        used_paths.append(path)
    if not augmented:
        raise ScanError("ни один файл не удалось прочитать")
    result.data = np.concatenate(augmented)
    result.augmented_images = result.data.shape[0]
    result.labels, result.classes = build_labels(used_paths, root,
                                                 variants)
    result.seconds = time.perf_counter() - start
    return result


class ParallelPipeline:
    """Producer-consumer конвейер с пулом процессов или потоков."""

    def __init__(self, root, extensions, size, mode, variants, seed,
                 num_threads=4, num_workers=4, pool_kind="process",
                 queue_size=32):
        """Сохраняет параметры и создаёт очереди и блокировку."""
        self.root = root
        self.extensions = extensions
        self.size = size
        self.mode = mode
        self.variants = variants
        self.seed = seed
        self.num_threads = num_threads
        self.num_workers = num_workers
        self.pool_kind = pool_kind
        self.path_queue = queue.Queue(maxsize=queue_size)
        self.array_queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.files_found = 0
        self.files_loaded = 0
        self.files_failed = 0
        self.augmented_count = 0
        self.results = {}
        self.paths = {}
        self.worker_pids = set()
        self.errors = []

    def _producer(self):
        """Поток-производитель: кладёт (номер, путь) в path_queue."""
        logger.info("Производитель запущен")
        try:
            for index, path in enumerate(find_files(self.root,
                                                    self.extensions)):
                if self.stop_event.is_set():
                    break
                self.path_queue.put((index, path))
                with self.lock:
                    self.files_found += 1
                logger.debug("В очередь путей: %s", path.name)
        except ScanError as error:
            with self.lock:
                self.errors.append(str(error))
            logger.error("Ошибка обхода каталога: %s", error)
        finally:
            for _ in range(self.num_threads):
                self.path_queue.put(SENTINEL)
            logger.info("Производитель закончил, путей в очереди: %d",
                        self.files_found)

    def _consumer(self):
        """Поток-потребитель: читает файлы, кладёт массивы в array_queue."""
        logger.info("Потребитель запущен")
        while True:
            item = self.path_queue.get()
            try:
                if item is SENTINEL or self.stop_event.is_set():
                    break
                index, path = item
                try:
                    image, _ = load_image(path, self.size, self.mode)
                except FileLoadError as error:
                    with self.lock:
                        self.files_failed += 1
                    logger.warning("Пропущен файл: %s", error)
                    continue
                with self.lock:
                    self.files_loaded += 1
                    loaded = self.files_loaded
                self.array_queue.put((index, path, image))
                if loaded % PROGRESS_EVERY == 0:
                    logger.info("Прочитано файлов: %d", loaded)
                logger.debug("Прочитан %s", path.name)
            finally:
                self.path_queue.task_done()
        self.array_queue.put(SENTINEL)
        logger.info("Потребитель завершает работу")

    def _on_result(self, result):
        """Callback пула: сохраняет результат под защитой Lock."""
        index, variants_array, pid = result
        with self.lock:
            self.results[index] = variants_array
            self.worker_pids.add(pid)
            self.augmented_count += 1
            done = self.augmented_count
        if done % PROGRESS_EVERY == 0:
            logger.info("Аугментировано изображений: %d (последнее — "
                        "воркер PID %d)", done, pid)

    def _on_error(self, error):
        """Callback ошибки пула: записывает ошибку в лог."""
        with self.lock:
            self.errors.append(repr(error))
        logger.error("Ошибка в воркере пула: %r", error)

    def _create_pool(self):
        """Создаёт пул процессов или пул потоков."""
        if self.pool_kind == "process":
            return multiprocessing.Pool(processes=self.num_workers)
        return multiprocessing.pool.ThreadPool(processes=self.num_workers)

    def _drain_queues(self):
        """Очищает очереди, чтобы потоки не зависли на put()."""
        for waiting_queue in (self.path_queue, self.array_queue):
            while True:
                try:
                    waiting_queue.get_nowait()
                except queue.Empty:
                    break

    def run(self):
        """Запускает конвейер и возвращает RunResult."""
        start = time.perf_counter()
        threads = [threading.Thread(target=self._producer, name="Producer")]
        threads += [
            threading.Thread(target=self._consumer,
                             name=f"Consumer-{number}")
            for number in range(1, self.num_threads + 1)
        ]
        for thread in threads:
            thread.start()
        pool = self._create_pool()
        logger.info("Пул (%s) из %d воркеров создан", self.pool_kind,
                    self.num_workers)
        try:
            finished_consumers = 0
            while finished_consumers < self.num_threads:
                item = self.array_queue.get()
                if item is SENTINEL:
                    finished_consumers += 1
                    continue
                index, path, image = item
                self.paths[index] = path
                pool.apply_async(
                    augment_image,
                    (index, image, self.variants, self.seed),
                    callback=self._on_result,
                    error_callback=self._on_error,
                )
            pool.close()
            pool.join()
        except BaseException:
            self.stop_event.set()
            pool.terminate()
            pool.join()
            self._drain_queues()
            raise
        finally:
            for thread in threads:
                while thread.is_alive():
                    thread.join(timeout=0.1)
                    if self.stop_event.is_set():
                        self._drain_queues()
        logger.info("Все потоки и воркеры завершены")

        if self.errors:
            raise ScanError(f"ошибки при обработке: {self.errors[0]}")
        if not self.results:
            raise ScanError("ни один файл не удалось прочитать")
        order = sorted(self.results)
        mode = "processes" if self.pool_kind == "process" else "threads"
        result = RunResult(mode=mode)
        result.data = np.concatenate([self.results[i] for i in order])
        result.augmented_images = result.data.shape[0]
        result.labels, result.classes = build_labels(
            [self.paths[i] for i in order], self.root, self.variants
        )
        result.files_found = self.files_found
        result.files_loaded = self.files_loaded
        result.files_failed = self.files_failed
        result.worker_pids = sorted(self.worker_pids)
        result.seconds = time.perf_counter() - start
        return result
