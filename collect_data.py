"""
Сборщик датасетов. Скачивает код из публичных GitHub-репозиториев
через GitHub API (без токена лимит 60 запросов/час, с токеном — 5000).

Запуск (по пресетам — самый простой способ):
    python collect_data.py --langs python js java php web sql
    python collect_data.py --langs all                    # всё сразу

Запуск с явным списком репозиториев:
    python collect_data.py --repos psf/requests pallets/flask --extensions .py

Если упирается в rate limit GitHub — можно положить токен:
    set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import requests
from tqdm import tqdm


# ---------- Пресеты языков ----------
# Подобраны "чистые" учебные репозитории: алгоритмы, snippet'ы, туториалы.
# Это даёт лучший сигнал для маленькой модели, чем большие реальные кодовые базы.

LANGUAGE_PRESETS: dict[str, dict] = {
    "python": {
        "extensions": (".py",),
        "repos": [
            "TheAlgorithms/Python",
            "geekcomputers/Python",
            "norvig/pytudes",
        ],
    },
    "js": {
        "extensions": (".js", ".mjs"),
        "repos": [
            "TheAlgorithms/JavaScript",
            "trekhleb/javascript-algorithms",
            "30-seconds/30-seconds-of-code",
        ],
    },
    "java": {
        "extensions": (".java",),
        "repos": [
            "TheAlgorithms/Java",
            "iluwatar/java-design-patterns",
            "winterbe/java8-tutorial",
        ],
    },
    "php": {
        "extensions": (".php",),
        "repos": [
            "TheAlgorithms/PHP",
            "DesignPatternsPHP/DesignPatternsPHP",
            "thephpleague/uri",
        ],
    },
    "web": {  # HTML + CSS вместе — обычно встречаются в одних репах
        "extensions": (".html", ".htm", ".css"),
        "repos": [
            "phuocng/html-dom",
            "phuocng/css-layout",
            "necolas/normalize.css",
        ],
    },
    "sql": {
        "extensions": (".sql",),
        "repos": [
            "ptwobrussell/Mining-the-Social-Web",  # есть .sql снапшоты
            "TheAlgorithms/SQL",
            "datacharmer/test_db",
        ],
    },
}


def gh_headers() -> dict:
    h = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def fetch_repo_files(
    repo: str,
    extensions: tuple[str, ...],
    max_files: int = 200,
    max_bytes_per_file: int = 50_000,
) -> list[tuple[str, str]]:
    """
    Возвращает список (path, content) для файлов с подходящими расширениями
    из main/master ветки.
    """
    out: list[tuple[str, str]] = []

    api = f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1"
    r = requests.get(api, timeout=30, headers=gh_headers())
    if r.status_code != 200:
        print(f"  ! {repo}: {r.status_code} {r.text[:160]}")
        return out

    tree = r.json().get("tree", [])
    matched = [
        t for t in tree
        if t.get("type") == "blob" and t.get("path", "").lower().endswith(extensions)
    ]
    matched = matched[:max_files]
    if not matched:
        print(f"  · {repo}: ни одного файла {extensions}")
        return out

    raw_base = f"https://raw.githubusercontent.com/{repo}/HEAD"
    for item in tqdm(matched, desc=f"  {repo}", leave=False):
        path = item["path"]
        url = f"{raw_base}/{path}"
        try:
            rr = requests.get(url, timeout=30)
            if rr.status_code == 200 and len(rr.text) <= max_bytes_per_file:
                out.append((path, rr.text))
        except requests.RequestException:
            continue
        time.sleep(0.05)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--langs", nargs="+", default=["python"],
        help=f"Какие языки качать. Доступно: {', '.join(LANGUAGE_PRESETS)}, all"
    )
    parser.add_argument(
        "--repos", nargs="+", default=None,
        help="Свои репозитории (owner/name). Используется вместе с --extensions"
    )
    parser.add_argument(
        "--extensions", nargs="+", default=None,
        help="Расширения для --repos, например: .py .js. Если не указаны — все"
    )
    parser.add_argument("--max-files", type=int, default=300,
                        help="Максимум файлов с одного репо")
    args = parser.parse_args()

    project = Path(__file__).parent
    data_dir = project / "data"
    data_dir.mkdir(exist_ok=True)

    # Собираем задания: (repo, extensions, label)
    tasks: list[tuple[str, tuple[str, ...], str]] = []

    if args.repos:
        ext = tuple(e if e.startswith(".") else f".{e}" for e in (args.extensions or [""]))
        for r in args.repos:
            tasks.append((r, ext, "custom"))
    else:
        langs = list(LANGUAGE_PRESETS) if "all" in args.langs else args.langs
        for lang in langs:
            if lang not in LANGUAGE_PRESETS:
                print(f"⚠ Неизвестный язык: {lang}. Доступно: {list(LANGUAGE_PRESETS)}")
                continue
            preset = LANGUAGE_PRESETS[lang]
            for r in preset["repos"]:
                tasks.append((r, preset["extensions"], lang))

    if not tasks:
        raise SystemExit("Нет ни одной задачи на скачивание")

    print(f"Задач: {len(tasks)}")
    if not os.environ.get("GITHUB_TOKEN"):
        print("ℹ GITHUB_TOKEN не задан — лимит 60 запросов/час. "
              "Если упрётся, возьми токен на github.com/settings/tokens и положи в env.")

    total = 0
    by_lang: dict[str, int] = {}
    for repo, ext, label in tasks:
        print(f"\n[{label}] {repo}  ({', '.join(ext)})")
        files = fetch_repo_files(repo, ext, max_files=args.max_files)
        slug = f"{label}__{repo.replace('/', '__')}"
        target = data_dir / slug
        target.mkdir(parents=True, exist_ok=True)
        for path, content in files:
            safe = path.replace("/", "__").replace("\\", "__")
            (target / safe).write_text(content, encoding="utf-8")
            total += 1
            by_lang[label] = by_lang.get(label, 0) + 1
        print(f"   → {len(files)} файлов")

    print(f"\nГотово. Всего файлов: {total}")
    for lang, n in sorted(by_lang.items()):
        print(f"  {lang}: {n}")
    print(f"Данные: {data_dir}")


if __name__ == "__main__":
    main()
