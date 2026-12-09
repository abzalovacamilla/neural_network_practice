"""Генератор тестовых картинок и CSV для частей 2 и 3."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw

TABLE_HEADER = ["temperature", "humidity", "pressure", "co2"]


def random_color(rng):
    """Возвращает случайный цвет RGB."""
    return tuple(int(value) for value in rng.integers(30, 256, 3))


def draw_shape(shape, size, rng):
    """Рисует круг или квадрат на случайном фоне."""
    image = Image.new("RGB", (size, size), random_color(rng))
    draw = ImageDraw.Draw(image)
    margin = int(size * rng.uniform(0.1, 0.3))
    box = (margin, margin, size - margin, size - margin)
    if shape == "circle":
        draw.ellipse(box, fill=random_color(rng))
    else:
        draw.rectangle(box, fill=random_color(rng))
    return image


def create_images(images_dir, count, rng):
    """Создаёт картинки двух классов и один битый файл."""
    created = 0
    for shape, folder, extension in (("circle", "circles", ".png"),
                                     ("square", "squares", ".jpg")):
        class_dir = images_dir / folder
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            size = int(rng.integers(24, 97))
            image = draw_shape(shape, size, rng)
            image.save(class_dir / f"{shape}_{index:03d}{extension}")
            created += 1
    broken_path = images_dir / "broken.png"
    broken_path.write_bytes(b"this is not a real image")
    return created + 1


def create_tables(tables_dir, file_count, rng):
    """Создаёт CSV-файлы с показаниями датчиков."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    for index in range(1, file_count + 1):
        rows = int(rng.integers(40, 81))
        table = np.column_stack([
            rng.normal(22, 2, rows).round(1),
            rng.uniform(30, 60, rows).round(1),
            rng.normal(1013, 5, rows).round(1),
            rng.integers(400, 1500, rows),
        ])
        path = tables_dir / f"sensors_{index}.csv"
        with path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(TABLE_HEADER)
            for row in table:
                writer.writerow([f"{value:g}" for value in row])
    return file_count


def main():
    """Разбирает аргументы и создаёт тестовые файлы."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Генерация тестовых картинок и CSV"
    )
    parser.add_argument("--output-dir",
                        default=os.getenv("DATA_PATH", "data/input"),
                        help="куда сохранить (иначе DATA_PATH)")
    parser.add_argument("--count", type=int, default=40,
                        help="картинок каждого класса (по умолчанию 40)")
    parser.add_argument("--tables", type=int, default=3,
                        help="количество CSV-файлов (по умолчанию 3)")
    parser.add_argument("--seed", type=int, default=7,
                        help="зерно генератора (по умолчанию 7)")
    args = parser.parse_args()
    if args.count < 1 or args.tables < 1:
        parser.error("--count и --tables должны быть больше 0")
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    images = create_images(output_dir / "images", args.count, rng)
    tables = create_tables(output_dir / "tables", args.tables, rng)
    print(f"Создано изображений: {images} (в т.ч. 1 битый) в "
          f"{output_dir / 'images'}")
    print(f"Создано CSV-файлов: {tables} в {output_dir / 'tables'}")


if __name__ == "__main__":
    main()
