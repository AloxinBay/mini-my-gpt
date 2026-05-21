"""
Сборщик датасетов. Скачивает Python-код из публичных GitHub-репозиториев
через GitHub API (без токена есть лимит 60 запросов/час, обычно хватает).

Запуск:
    python collect_data.py
    python collect_data.py --repos psf/requests pallets/flask
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests
from tqdm import tqdm


# Публичные репы со чистым простым Python-кодом (хороший материал для обучения)
DEFAULT_REPOS = [
    "TheAlgorithms/Python",       # реализации алгоритмов
    "geekcomputers/Python",       # маленькие скрипты
    "norvig/pytudes",             # учебные задачи
]


def fetch_repo_files(repo: str, max_files: int = 200, max_bytes_per_file: int = 50_000) -> list[tuple[str, str]]:
    """
    Возвращает список (path, content) для .py файлов из main/master ветки.
    """
    out: list[tuple[str, str]] = []

    # Получаем дерево репозитория
    api = f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1"
    r = requests.get(api, timeout=30)
    if r.status_code != 200:
        print(f"  ! Не удалось получить дерево {repo}: {r.status_code} {r.text[:200]}")
        return out

    tree = r.json().get("tree", [])
    py_files = [t for t in tree if t.get("type") == "blob" and t.get("path", "").endswith(".py")]
    py_files = py_files[:max_files]

    raw_base = f"https://raw.githubusercontent.com/{repo}/HEAD"
    for item in tqdm(py_files, desc=f"  {repo}"):
        path = item["path"]
        url = f"{raw_base}/{path}"
        try:
            rr = requests.get(url, timeout=30)
            if rr.status_code == 200 and len(rr.text) <= max_bytes_per_file:
                out.append((path, rr.text))
        except requests.RequestException:
            continue
        time.sleep(0.05)  # лёгкая пауза, чтобы не упереться в rate limit
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="+", default=DEFAULT_REPOS, help="Список репозиториев в формате owner/name")
    parser.add_argument("--max-files", type=int, default=150, help="Максимум файлов с одного репо")
    args = parser.parse_args()

    project = Path(__file__).parent
    data_dir = project / "data"
    data_dir.mkdir(exist_ok=True)

    total = 0
    for repo in args.repos:
        print(f"\nСкачиваю {repo}...")
        files = fetch_repo_files(repo, max_files=args.max_files)
        # Сохраняем в data/<owner>__<name>/...
        slug = repo.replace("/", "__")
        target = data_dir / slug
        target.mkdir(parents=True, exist_ok=True)
        for path, content in files:
            safe = path.replace("/", "__").replace("\\", "__")
            (target / safe).write_text(content, encoding="utf-8")
            total += 1

    print(f"\nГотово. Сохранено файлов: {total}")
    print(f"Данные: {data_dir}")


if __name__ == "__main__":
    main()
