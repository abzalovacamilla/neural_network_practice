"""Обход каталога и преобразование файлов в единый массив NumPy."""
import csv
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif",
                    ".tiff"}
TABLE_EXTENSIONS = {".csv"}

logger = logging.getLogger(__name__)


class ScanError(Exception):
    """Общая ошибка подготовки данных."""


class NoFilesFoundError(ScanError):
    """В каталоге нет файлов с нужными расширениями."""


class MixedFormatsError(ScanError):
    """Запрошены одновременно изображения и таблицы."""


class FileLoadError(ScanError):
    """Файл не удалось прочитать."""


@dataclass
class PrepareStats:
    """Статистика выполнения команды prepare."""

    kind: str = ""
    files_found: int = 0
    files_processed: int = 0
    files_skipped: int = 0
    skipped_files: list = field(default_factory=list)
    source_bytes: int = 0
    min_source_size: tuple = ()
    max_source_size: tuple = ()
    classes: list = field(default_factory=list)
    output_path: str = ""
    output_shape: tuple = ()
    output_dtype: str = ""
    output_bytes: int = 0
    value_min: float = 0.0
    value_max: float = 0.0
    elapsed_seconds: float = 0.0

    def to_dict(self):
        """Возвращает статистику в виде словаря."""
        return asdict(self)

    def format_report(self):
        """Возвращает статистику в виде текста для терминала."""
        if self.kind == "image":
            sizes = (f"от {self.min_source_size[0]}x"
                     f"{self.min_source_size[1]} до "
                     f"{self.max_source_size[0]}x"
                     f"{self.max_source_size[1]} px")
        else:
            sizes = (f"от {self.min_source_size[0]} до "
                     f"{self.max_source_size[0]} строк в файле")
        lines = [
            "========== Статистика prepare ==========",
            f"Тип данных:            {self.kind}",
            f"Найдено файлов:        {self.files_found}",
            f"Обработано:            {self.files_processed}",
            f"Пропущено (ошибки):    {self.files_skipped}",
            f"Исходные размеры:      {sizes}",
            f"Объём исходных файлов: {format_bytes(self.source_bytes)}",
        ]
        if self.classes:
            lines.append(f"Классы (по папкам):    "
                         f"{', '.join(self.classes)}")
        lines += [
            f"Итоговый массив:       {self.output_shape}, "
            f"{self.output_dtype}",
            f"Диапазон значений:     {self.value_min:.3f} ... "
            f"{self.value_max:.3f}",
            f"Сохранено в:           {self.output_path} "
            f"({format_bytes(self.output_bytes)})",
            f"Время обработки:       {self.elapsed_seconds:.2f} с",
            "========================================",
        ]
        return "\n".join(lines)


def format_bytes(size):
    """Переводит число байт в строку вида '12.3 КБ'."""
    if size < 1024:
        return f"{size} Б"
    for unit in ("КБ", "МБ", "ГБ"):
        size /= 1024
        if size < 1024 or unit == "ГБ":
            break
    return f"{size:.1f} {unit}"


def detect_kind(extensions):
    """Возвращает 'image' или 'table' по списку расширений."""
    extensions = set(extensions)
    unknown = extensions - IMAGE_EXTENSIONS - TABLE_EXTENSIONS
    if unknown:
        raise ScanError(
            f"неподдерживаемые расширения: {', '.join(sorted(unknown))}"
        )
    has_images = bool(extensions & IMAGE_EXTENSIONS)
    has_tables = bool(extensions & TABLE_EXTENSIONS)
    if has_images and has_tables:
        raise MixedFormatsError(
            "нельзя смешивать изображения и CSV в одном массиве — "
            "запустите prepare отдельно для каждого типа"
        )
    return "image" if has_images else "table"


def find_files(root, extensions):
    """Рекурсивно находит файлы с нужными расширениями (Path.rglob)."""
    root = Path(root)
    if not root.is_dir():
        raise ScanError(f"папка не найдена: {root}")
    allowed = {extension.lower() for extension in extensions}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed:
            yield path


def load_image(path, size, mode="RGB"):
    """Читает картинку, приводит к size x size и делит на 255."""
    try:
        with Image.open(path) as image:
            original_size = image.size
            prepared = image.convert(mode).resize((size, size))
            pixels = np.asarray(prepared, dtype=np.float32)
    except (OSError, ValueError) as error:
        raise FileLoadError(f"{path}: не удалось прочитать "
                            f"изображение ({error})") from error
    if pixels.ndim == 2:
        pixels = pixels[..., np.newaxis]
    return pixels / 255.0, original_size


def load_table(path):
    """Читает CSV с заголовком в массив чисел float32."""
    rows = []
    try:
        with Path(path).open(encoding="utf-8", newline="") as csv_file:
            reader = csv.reader(csv_file)
            next(reader, None)
            for row in reader:
                if row:
                    rows.append([float(value) for value in row])
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise FileLoadError(f"{path}: не удалось прочитать CSV "
                            f"({error})") from error
    if not rows:
        raise FileLoadError(f"{path}: в файле нет строк с данными")
    try:
        return np.array(rows, dtype=np.float32)
    except ValueError as error:
        raise FileLoadError(f"{path}: строки разной длины") from error


def minmax_normalize(table):
    """Нормализует каждый столбец в диапазон от 0 до 1."""
    column_min = table.min(axis=0)
    column_range = table.max(axis=0) - column_min
    column_range[column_range == 0] = 1.0
    return (table - column_min) / column_range


def class_of(path, root):
    """Имя класса — первая папка внутри root ('' если файл в корне)."""
    relative = Path(path).relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else ""


def save_array(data, output_path):
    """Сохраняет массив в .npy, проверив место и сделав резервную копию."""
    output_path = Path(output_path)
    if output_path.suffix != ".npy":
        output_path = output_path.with_suffix(".npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output_path.parent).free
    if data.nbytes * 1.1 > free_bytes:
        raise ScanError(
            f"недостаточно места на диске: нужно "
            f"{format_bytes(data.nbytes)}, свободно "
            f"{format_bytes(free_bytes)}"
        )
    if output_path.exists():
        backup_path = output_path.with_suffix(".npy.bak")
        backup_path.unlink(missing_ok=True)
        shutil.move(output_path, backup_path)
        logger.info("Старый файл сохранён как %s", backup_path)
    np.save(output_path, data)
    return output_path


def prepare_dataset(root, extensions, output_path, size=32, mode="RGB"):
    """Находит, читает, нормализует и сохраняет файлы, возвращает stats."""
    start_time = time.perf_counter()
    root = Path(root)
    stats = PrepareStats(kind=detect_kind(extensions))
    files = list(find_files(root, extensions))
    stats.files_found = len(files)
    if not files:
        raise NoFilesFoundError(
            f"в папке {root} нет файлов с расширениями "
            f"{', '.join(extensions)}"
        )
    logger.info("Найдено файлов: %d в %s", len(files), root)

    arrays = []
    source_sizes = []
    used_files = []
    for path in files:
        try:
            if stats.kind == "image":
                array, source_size = load_image(path, size, mode)
            else:
                array = load_table(path)
                source_size = (array.shape[0],)
                if arrays and array.shape[1] != arrays[0].shape[1]:
                    raise FileLoadError(
                        f"{path}: {array.shape[1]} столбцов, а в первом "
                        f"файле {arrays[0].shape[1]}"
                    )
        except FileLoadError as error:
            stats.files_skipped += 1
            stats.skipped_files.append(str(path))
            logger.warning("Пропущен файл: %s", error)
            continue
        arrays.append(array)
        source_sizes.append(source_size)
        used_files.append(path)
        stats.source_bytes += path.stat().st_size
        logger.debug("Прочитан %s -> %s", path, array.shape)

    if not arrays:
        raise ScanError("ни один файл не удалось прочитать")

    if stats.kind == "image":
        data = np.stack(arrays)
    else:
        data = minmax_normalize(np.vstack(arrays))
    stats.files_processed = len(arrays)
    stats.min_source_size = min(source_sizes)
    stats.max_source_size = max(source_sizes)

    saved_path = save_array(data, output_path)
    file_classes = [class_of(path, root) for path in used_files]
    if stats.kind == "image" and all(file_classes):
        stats.classes = sorted(set(file_classes))
        labels = np.array(
            [stats.classes.index(name) for name in file_classes]
        )
        labels_path = saved_path.with_name(saved_path.stem + "_labels.npy")
        np.save(labels_path, labels)
        logger.info("Метки классов сохранены в %s", labels_path)

    stats.output_path = str(saved_path)
    stats.output_shape = tuple(data.shape)
    stats.output_dtype = str(data.dtype)
    stats.output_bytes = saved_path.stat().st_size
    stats.value_min = float(data.min())
    stats.value_max = float(data.max())
    stats.elapsed_seconds = time.perf_counter() - start_time

    meta = stats.to_dict()
    meta["files"] = [str(path) for path in used_files]
    meta_path = saved_path.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as meta_file:
        json.dump(meta, meta_file, ensure_ascii=False, indent=2)
    return stats
