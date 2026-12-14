"""Аугментация изображений: повороты, отражения, шум, яркость, размытие."""
import os
from pathlib import Path

import numpy as np
from PIL import Image


def rotate(image, angle_degrees):
    """Поворачивает изображение на угол с билинейной интерполяцией."""
    height, width = image.shape[:2]
    angle = np.deg2rad(angle_degrees)
    center_y, center_x = (height - 1) / 2, (width - 1) / 2
    rows, columns = np.indices((height, width), dtype=np.float32)
    shifted_y, shifted_x = rows - center_y, columns - center_x
    source_x = (np.cos(angle) * shifted_x + np.sin(angle) * shifted_y
                + center_x)
    source_y = (-np.sin(angle) * shifted_x + np.cos(angle) * shifted_y
                + center_y)
    x0 = np.clip(np.floor(source_x).astype(int), 0, width - 1)
    y0 = np.clip(np.floor(source_y).astype(int), 0, height - 1)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    weight_x = np.clip(source_x - x0, 0, 1)[..., np.newaxis]
    weight_y = np.clip(source_y - y0, 0, 1)[..., np.newaxis]
    top = image[y0, x0] * (1 - weight_x) + image[y0, x1] * weight_x
    bottom = image[y1, x0] * (1 - weight_x) + image[y1, x1] * weight_x
    rotated = top * (1 - weight_y) + bottom * weight_y
    outside = ((source_x < 0) | (source_x > width - 1)
               | (source_y < 0) | (source_y > height - 1))
    rotated[outside] = 0.0
    return rotated


def flip(image, rng):
    """Случайно отражает изображение по горизонтали и/или вертикали."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.3:
        image = image[::-1, :]
    return image


def add_noise(image, rng, sigma=0.05):
    """Добавляет гауссов шум и обрезает значения в диапазон 0…1."""
    noisy = image + rng.normal(0.0, sigma, image.shape)
    return np.clip(noisy, 0.0, 1.0)


def adjust_brightness(image, rng):
    """Случайно меняет яркость и контраст."""
    contrast = rng.uniform(0.8, 1.2)
    brightness = rng.uniform(-0.1, 0.1)
    adjusted = (image - 0.5) * contrast + 0.5 + brightness
    return np.clip(adjusted, 0.0, 1.0)


def blur(image, radius=2):
    """Размывает изображение скользящим средним по строкам и столбцам."""
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)),
                    mode="edge")
    rows_blurred = np.apply_along_axis(
        lambda line: np.convolve(line, kernel, mode="valid"), 1, padded
    )
    return np.apply_along_axis(
        lambda line: np.convolve(line, kernel, mode="valid"), 0,
        rows_blurred,
    )


def augment_image(index, image, variants, seed):
    """Создаёт variants вариантов картинки (uint8), возвращает
    (index, массив, PID)."""
    rng = np.random.default_rng(seed + index)
    results = []
    for _ in range(variants):
        variant = rotate(image, rng.uniform(-30, 30))
        variant = flip(variant, rng)
        variant = adjust_brightness(variant, rng)
        variant = blur(variant, radius=1)
        variant = add_noise(variant, rng)
        results.append(np.round(variant * 255).astype(np.uint8))
    return index, np.stack(results), os.getpid()


def save_preview(variants_array, output_path):
    """Склеивает варианты одной картинки в полосу и сохраняет PNG."""
    pixels = np.concatenate(list(variants_array), axis=1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output_path)
    return output_path
