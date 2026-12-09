# Часть 2. CLI-утилита для подготовки данных

Утилита командной строки (argparse) с двумя командами:

- `prepare` — рекурсивно обходит каталог, находит файлы с указанными
  расширениями, превращает их в массивы NumPy, нормализует значения
  и сохраняет объединённый массив в `.npy`, выводя статистику;
- `doctor` — проверяет окружение: Python, библиотеки, CUDA
  (`nvidia-smi`), рабочую директорию, папки и свободное место.

## Структура

```
part2_prepare/app/
├── __init__.py
├── cli.py             — точка входа, подкоманды prepare и doctor
├── config.py          — настройки: CLI -> переменные окружения -> по умолчанию
├── scanner.py         — обход каталога (pathlib), чтение, нормализация, сохранение
├── doctor.py          — проверки окружения (subprocess, shutil, importlib)
├── logging_config.py  — логи в консоль и в файл logs/part2.log
└── sample_data.py     — генератор тестовых картинок и CSV
```

## Запуск

Из корня репозитория с активированным окружением:

```bash
# тестовые данные: data/input/images (2 класса + битый файл), data/input/tables
python -m part2_prepare.app.sample_data

# картинки -> data/output/image_dataset.npy (+ _labels.npy и .json)
python -m part2_prepare.app.cli prepare --path data/input/images

# только png, оттенки серого, 16x16, свой файл
python -m part2_prepare.app.cli prepare --path data/input/images --ext png --mode L --size 16 --output data/output/circles_gray.npy

# CSV-таблицы -> data/output/table_dataset.npy
python -m part2_prepare.app.cli prepare --path data/input/tables --ext csv

# проверка окружения
python -m part2_prepare.app.cli doctor
```

## Обработка данных

- **Изображения** читаются через Pillow, приводятся к размеру `IMAGE_SIZE`
  и режиму `RGB`/`L`, значения делятся на 255 (диапазон 0…1).
  Класс определяется по имени подпапки, метки сохраняются в `*_labels.npy`.
- **CSV** читаются построчно, каждый столбец нормализуется методом min-max.
- Нечитаемые файлы пропускаются с предупреждением в логе.
- Перед сохранением проверяется свободное место (`shutil.disk_usage`),
  старый результат переименовывается в `.npy.bak` (`shutil.move`).

## Настройки

Приоритет: аргумент CLI → переменная окружения / `.env` → значение по умолчанию.

| Переменная           | CLI           | По умолчанию   |
|----------------------|---------------|----------------|
| `DATA_PATH`          | `--path`      | `data/input`   |
| `OUTPUT_DIR`         | —             | `data/output`  |
| `PREPARE_EXTENSIONS` | `--ext`       | `png,jpg,jpeg` |
| `IMAGE_SIZE`         | `--size`      | `32`           |
| `IMAGE_MODE`         | `--mode`      | `RGB`          |
| `LOG_LEVEL`          | `--log-level` | `INFO`         |
| `LOG_DIR`            | `--log-dir`   | `logs`         |

Пример переопределения через окружение (PowerShell):

```powershell
$env:LOG_LEVEL = "DEBUG"
python -m part2_prepare.app.cli prepare --path data/input/tables --ext csv
Remove-Item Env:LOG_LEVEL
```

## Коды завершения

`0` — успех, `1` — ошибка данных или проверки, `2` — неверная настройка.
