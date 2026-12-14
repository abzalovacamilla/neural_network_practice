# Практическое задание по дисциплине «Основы нейронных сетей»

Автор: Абзалова Камилла
Направление: Прикладная информатика («Вычислительные машины, комплексы, системы и сети»)

Цель работы — закрепить практические навыки программирования на Python
применительно к разработке, обучению и эксплуатации нейросетевых моделей.

## Состав работы

| Часть | Папка | Содержание |
|-------|-------|------------|
| 1 | [`part1_mlp`](part1_mlp/README.md) | ООП-реализация многослойного перцептрона: прямой и обратный проход, обучение на батчах, сохранение весов, консольное меню, собственные исключения |
| 2 | [`part2_prepare`](part2_prepare/README.md) | CLI-утилита (argparse): `prepare` — обход каталога и сборка данных в `.npy`, `doctor` — проверка окружения через `subprocess` |
| 3 | [`part3_parallel`](part3_parallel/README.md) | Producer-consumer: многопоточное чтение файлов, многопроцессорная аугментация, сравнение производительности в `performance_report.json` |

## Структура проекта

```
neural_network_practice/
├── part1_mlp/          — часть 1: перцептрон и консольное меню
│   ├── app/
│   └── README.md
├── part2_prepare/      — часть 2: CLI prepare / doctor
│   ├── app/
│   └── README.md
├── part3_parallel/     — часть 3: потоки, процессы, аугментация
│   ├── app/
│   ├── performance_report.json
│   └── README.md
├── data/
│   ├── input/          — исходные данные (CSV, изображения)
│   └── output/         — результаты (в git не хранятся)
├── logs/               — лог-файлы (в git не хранятся)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Установка

Требуется Python 3.10 или новее.

```bash
git clone https://github.com/abzalovacamilla/neural_network_practice.git
cd neural_network_practice
python -m venv venv
```

Активация окружения:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate
```

Установка зависимостей и настроек:

```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

## Быстрый запуск

Все команды выполняются из корня репозитория.

```bash
# Часть 1
python -m part1_mlp.app.generate_data
python -m part1_mlp.app.main

# Часть 2
python -m part2_prepare.app.sample_data
python -m part2_prepare.app.cli prepare --path data/input/images
python -m part2_prepare.app.cli doctor

# Часть 3
python -m part2_prepare.app.sample_data --output-dir data/input/part3 --count 200
python -m part3_parallel.app.performance
```

## Настройки

Параметры читаются в порядке: аргумент командной строки → переменная
окружения (файл `.env`) → значение по умолчанию. Пути в коде не захардкожены.
Полный список переменных — в `.env.example` и README каждой части.

## Качество кода

- стиль PEP8, проверка: `flake8 part1_mlp part2_prepare part3_parallel`;
- у каждого класса и публичной функции есть docstring;
- ошибки обрабатываются собственными классами исключений и логируются;
- каждая часть сдана отдельным коммитом.
