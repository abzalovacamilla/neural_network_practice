"""Команда doctor: проверка окружения (Python, библиотеки, CUDA, папки)."""
import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .scanner import format_bytes

MIN_PYTHON = (3, 10)
REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
    ("dotenv", "python-dotenv"),
]
OPTIONAL_PACKAGES = [
    ("matplotlib", "matplotlib"),
    ("tensorflow", "tensorflow"),
    ("torch", "torch"),
]
STATUS_MARKS = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}


@dataclass
class CheckResult:
    """Результат одной проверки: статус OK, WARN или FAIL."""

    name: str
    status: str
    details: str


def run_command(arguments, timeout=15):
    """Запускает внешнюю программу, возвращает (код, вывод) или None."""
    try:
        completed = subprocess.run(
            arguments, capture_output=True, text=True,
            timeout=timeout, check=False, errors="replace",
        )
    except (FileNotFoundError, PermissionError,
            subprocess.TimeoutExpired):
        return None
    output = (completed.stdout or completed.stderr).strip()
    return completed.returncode, output


def check_python():
    """Проверяет, что версия Python не ниже MIN_PYTHON."""
    version = platform.python_version()
    details = f"Python {version} ({sys.executable})"
    if sys.version_info[:2] >= MIN_PYTHON:
        return CheckResult("Python", "OK", details)
    needed = ".".join(str(part) for part in MIN_PYTHON)
    return CheckResult("Python", "FAIL", f"{details}, нужен {needed}+")


def check_package(module_name, distribution_name, required):
    """Проверяет, установлена ли библиотека, и узнаёт её версию."""
    if importlib.util.find_spec(module_name) is None:
        status = "FAIL" if required else "WARN"
        hint = (f"не установлена (pip install {distribution_name})"
                if required else "не установлена (необязательно)")
        return CheckResult(distribution_name, status, hint)
    try:
        version = importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        version = "версия неизвестна"
    return CheckResult(distribution_name, "OK", version)


def check_pip():
    """Узнаёт версию pip командой 'python -m pip --version'."""
    result = run_command([sys.executable, "-m", "pip", "--version"])
    if result is None or result[0] != 0:
        return CheckResult("pip", "WARN", "pip не отвечает")
    return CheckResult("pip", "OK", result[1].split(" from ")[0])


def check_git():
    """Узнаёт версию Git командой 'git --version'."""
    git_path = shutil.which("git")
    if git_path is None:
        return CheckResult("git", "WARN", "git не найден в PATH")
    result = run_command([git_path, "--version"])
    if result is None or result[0] != 0:
        return CheckResult("git", "WARN", "git не отвечает")
    return CheckResult("git", "OK", result[1])


def check_cuda():
    """Проверяет видеокарту NVIDIA через программу nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return CheckResult(
            "CUDA", "WARN",
            "nvidia-smi не найден — GPU NVIDIA нет, вычисления на CPU",
        )
    result = run_command([
        nvidia_smi, "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ])
    if result is None or result[0] != 0:
        return CheckResult("CUDA", "WARN", "nvidia-smi не ответил")
    return CheckResult("CUDA", "OK", result[1].replace("\n", "; "))


def check_directories(settings):
    """Проверяет рабочую директорию, папки из настроек и место на диске."""
    results = [CheckResult("Рабочая директория", "OK", str(Path.cwd()))]
    if settings.data_path.is_dir():
        file_count = sum(1 for path in settings.data_path.rglob("*")
                         if path.is_file())
        results.append(CheckResult(
            "DATA_PATH", "OK",
            f"{settings.data_path} (файлов: {file_count})",
        ))
    else:
        results.append(CheckResult(
            "DATA_PATH", "WARN", f"{settings.data_path} не существует",
        ))
    try:
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(settings.output_dir).free
        results.append(CheckResult(
            "OUTPUT_DIR", "OK",
            f"{settings.output_dir} (свободно {format_bytes(free)})",
        ))
    except OSError as error:
        results.append(CheckResult(
            "OUTPUT_DIR", "FAIL", f"нельзя создать папку: {error}",
        ))
    return results


def run_doctor(settings):
    """Выполняет все проверки и возвращает список CheckResult."""
    results = [check_python(), check_pip(), check_git()]
    for module_name, distribution_name in REQUIRED_PACKAGES:
        results.append(check_package(module_name, distribution_name, True))
    for module_name, distribution_name in OPTIONAL_PACKAGES:
        results.append(check_package(module_name, distribution_name, False))
    results.append(check_cuda())
    results.extend(check_directories(settings))
    return results


def format_results(results):
    """Превращает список проверок в таблицу для терминала."""
    width = max(len(result.name) for result in results)
    lines = ["============ Проверка окружения ============"]
    for result in results:
        mark = STATUS_MARKS[result.status]
        lines.append(f"{mark} {result.name:<{width}}  {result.details}")
    failed = sum(result.status == "FAIL" for result in results)
    warnings = sum(result.status == "WARN" for result in results)
    lines.append("============================================")
    lines.append(f"Итог: критических ошибок {failed}, "
                 f"предупреждений {warnings}")
    return "\n".join(lines)
