"""Работа с файлами и I/O."""
import json
import os
from pathlib import Path


def read_text_file(path):
    """Прочитать весь файл целиком."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text_file(path, content):
    """Записать строку в файл."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def append_to_file(path, content):
    """Дописать в конец файла."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)


def read_lines(path):
    """Прочитать файл построчно (без \\n на концах)."""
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_lines(path, lines):
    """Записать список строк в файл."""
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def count_lines(path):
    """Посчитать количество строк в файле."""
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def file_exists(path):
    """Проверить существование файла."""
    return os.path.isfile(path)


def get_file_size(path):
    """Размер файла в байтах."""
    return os.path.getsize(path)


def list_files(directory, extension=None):
    """Список файлов в директории, опционально с фильтром по расширению."""
    p = Path(directory)
    if not p.exists():
        return []
    if extension:
        return [str(f) for f in p.iterdir() if f.is_file() and f.suffix == extension]
    return [str(f) for f in p.iterdir() if f.is_file()]


def load_json(path):
    """Загрузить JSON из файла."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data, indent=2):
    """Сохранить данные в JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def copy_file(src, dst):
    """Скопировать файл."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())


def search_in_file(path, query):
    """Найти строки в файле, содержащие запрос."""
    matches = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if query in line:
                matches.append((i, line.rstrip("\n")))
    return matches


def find_files_recursive(root, pattern="*"):
    """Рекурсивный поиск файлов по паттерну."""
    return [str(p) for p in Path(root).rglob(pattern) if p.is_file()]


def ensure_directory(path):
    """Создать директорию если её нет."""
    Path(path).mkdir(parents=True, exist_ok=True)
