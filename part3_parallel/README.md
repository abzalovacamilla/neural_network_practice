# Часть 3. Многопоточное чтение и многопроцессорная аугментация

Программа читает изображения в нескольких потоках, выполняет
аугментацию (повороты, отражения, шум, яркость, размытие) в пуле
процессов и сравнивает время трёх режимов работы.

## Структура

```
part3_parallel/
├── app/
│   ├── __init__.py
│   ├── augment.py            — функции аугментации (CPU-bound)
│   ├── producer_consumer.py  — конвейер: потоки, очереди, Lock, пул
│   └── performance.py        — точка входа: три режима, отчёт
├── performance_report.json   — результат сравнения
└── README.md
```

## Архитектура (producer-consumer)

```
[Producer] --пути--> path_queue --> [Consumer-1..N] --массивы--> array_queue
 1 поток                              потоки читают файлы              |
                                                                       v
                                        [MainThread] -> Pool.apply_async(augment_image)
                                        callback сохраняет результат под threading.Lock
```

- `queue.Queue` с ограниченным размером — потокобезопасные очереди
  с обратным давлением (производитель ждёт, если потребители не успевают);
- общие счётчики и словарь результатов защищены `threading.Lock`;
- межпроцессный обмен — `multiprocessing.Pool.apply_async()` с `callback`;
- завершение: стоп-сигналы (`None`) в очередях, `pool.close()` + `pool.join()`,
  `thread.join()`; при ошибке — `pool.terminate()` и очистка очередей.
  После работы проверяется, что нет активных дочерних процессов и лишних потоков.

## Запуск

Из корня репозитория с активированным окружением:

```bash
# 400 тестовых картинок (2 класса + битый файл)
python -m part2_prepare.app.sample_data --output-dir data/input/part3 --count 200

# сравнение трёх режимов
python -m part3_parallel.app.performance

# параметры
python -m part3_parallel.app.performance --processes 6 --threads 4 --variants 8 --size 128
```

## Результаты (Windows, 12 логических процессоров, 400 изображений × 8 вариантов)

| Режим                     | Время, с | Ускорение |
|---------------------------|---------:|----------:|
| Последовательно (1 поток) |    23.46 |     x1.00 |
| Пул потоков (ThreadPool)  |    22.13 |     x1.06 |
| Пул процессов (Pool)      |    15.15 |     x1.55 |

Результаты всех режимов совпадают побитово, после работы не остаётся
зависших процессов и потоков. Пул потоков почти не ускоряет работу из-за
GIL: аугментация — CPU-bound задача с большим количеством Python-кода.
Пул процессов обходит GIL, но часть выигрыша съедают запуск процессов
на Windows (spawn) и передача данных между процессами.

## Настройки

| Переменная         | CLI           | По умолчанию                             |
|--------------------|---------------|------------------------------------------|
| `DATA_PATH`        | `--path`      | `data/input` (+ `AUGMENT_SUBDIR`)        |
| `AUGMENT_SUBDIR`   | —             | `part3/images`                           |
| `AUGMENT_SIZE`     | `--size`      | `128`                                    |
| `AUGMENT_VARIANTS` | `--variants`  | `8`                                      |
| `NUM_THREADS`      | `--threads`   | `4`                                      |
| `NUM_PROCESSES`    | `--processes` | число процессоров                        |
| `OUTPUT_DIR`       | `--output`    | `data/output/augmented_dataset.npy`      |
| `REPORT_PATH`      | `--report`    | `part3_parallel/performance_report.json` |
| `LOG_LEVEL`        | `--log-level` | `INFO`                                   |
