# MiniCoderGPT — своя нейросеть с нуля

Маленькая GPT-подобная модель на чистом PyTorch. Сначала учится на коде, потом дообучается на диалогах и превращается в ассистента, с которым можно общаться и просить помочь с кодом. Без внешних API — вся архитектура своя.

## Что внутри

- `model.py` — архитектура трансформера (attention, blocks, GPT)
- `tokenizer.py` — BPE-токенизатор с нуля + чат-спецтокены
- `chat_format.py` — разметка диалогов и маска лосса для fine-tune
- `dataset.py` — датасет для pretrain на коде
- `chat_dataset.py` — датасет для fine-tune на диалогах
- `train.py` — pretrain на коде
- `train_chat.py` — supervised fine-tune на диалогах
- `chat.py` — интерактивный чат
- `generate.py` — простое продолжение кода (без диалога)
- `collect_data.py` — скачивание кода с GitHub
- `examples/` — примеры кода для обучения
- `dialogs/` — диалоги в формате JSONL для fine-tune
- `data/` — собранные датасеты
- `checkpoints/` — сохранённые веса

## Установка

```cmd
pip install -r requirements.txt
```

## Быстрый старт (полный пайплайн)

```cmd
run_all.bat
```

Или по шагам:

```cmd
python tokenizer.py                       :: 1) BPE + спецтокены чата
python train.py --epochs 3                :: 2) Pretrain на коде (изучает синтаксис)
python train_chat.py --epochs 8           :: 3) Fine-tune на диалогах (учится отвечать)
python chat.py                            :: 4) Общение с моделью
```

## Как идёт обучение

**Стадия 1 — pretrain (`train.py`).** Модель ест код из `examples/` и `data/` и учится предсказывать следующий токен. На выходе она умеет продолжать код, но разговаривать ещё не может.

**Стадия 2 — fine-tune (`train_chat.py`).** Модель доучивается на JSONL-диалогах из `dialogs/`. Каждый пример размечен спецтокенами:

```
<|system|>...<|end|><|user|>вопрос<|end|><|assistant|>ответ<|end|>
```

Лосс считается **только** на токенах ответов ассистента (через `IGNORE_INDEX = -100`). Поэтому модель учится отвечать, а не переписывать вопрос.

## Чат

```cmd
python chat.py
```

Команды внутри чата:
- `/clear` — забыть историю
- `/system <текст>` — поменять системную инструкцию
- `/quit` — выход

Один вопрос без интерактива:
```cmd
python chat.py --once "Напиши функцию для сортировки пузырьком"
```

## Свои диалоги

Положи `.jsonl` файл в `dialogs/` (по примеру `seed_dialogs.jsonl`):

```json
{"system": "Ты — ассистент-программист.", "messages": [{"role": "user", "content": "Как развернуть строку?"}, {"role": "assistant", "content": "В Python используй срез: `s[::-1]`."}]}
```

Каждая строка — один диалог. Допускается несколько user/assistant ходов. Затем:

```cmd
python train_chat.py --epochs 8
```

Модель догрузит последний `chat_*.pt` чекпоинт и доучится на новых данных.

## Реальные ограничения

Это учебная модель. На указанных параметрах (~85M параметров на T4 с FP16) она научится:

- держать формат чата (user → assistant)
- отвечать на простые вопросы по Python/JS/Java/PHP/HTML/CSS/SQL
- генерировать короткие функции по описанию на знакомых языках
- продолжать код по началу

Чтобы реально получить осмысленные ответы, нужно:
- больше диалогов (хотя бы тысячи примеров) — наполняй `dialogs/*.jsonl`
- больше эпох fine-tune
- больше pretrain-данных (через `collect_data.py --langs all`)
- крупнее модель (поднимай `--n-layer`, `--n-head`, `--n-embd`)

Качество масштабируется с данными и компьютом — это закон жанра.

## Бюджет времени (Colab T4, бесплатный тариф)

Все цифры приблизительные, зависят от загрузки серверов Colab:

| Шаг | Время | Что делает |
|-----|-------|------------|
| Скачивание данных (`collect_data.py --langs all`) | 5-15 мин | GitHub API, ~3-5K файлов |
| Обучение токенизатора (BPE 8K) | 3-8 мин | На корпусе ~30-80MB кода |
| **Pretrain** (15 эпох, 85M, FP16) | 40-90 мин | На полном мультиязычном корпусе |
| **Fine-tune чата** (25 эпох, ~110 диалогов) | 5-15 мин | Модель учится отвечать |
| Генерация тестовых ответов | <1 мин | Несколько one-shot |
| **Итого** | **~1-2 часа** | До работающего чата |

Бесплатный T4 в Colab даётся на ~3-4 часа подряд, так что всё влезает с запасом. Если хочется крупнее модель или больше эпох — уменьшай `--max-files` при сборе данных или докупай Colab Pro.

## Языки в pretrain (`collect_data.py --langs ...`)

Доступные пресеты:
- `python` — Python (TheAlgorithms/Python и др.)
- `js` — JavaScript (TheAlgorithms/JavaScript, 30-seconds-of-code)
- `java` — Java (TheAlgorithms/Java, design-patterns)
- `php` — PHP (TheAlgorithms/PHP, DesignPatternsPHP)
- `web` — HTML + CSS (html-dom, normalize.css)
- `sql` — SQL (TheAlgorithms/SQL, test_db)
- `all` — всё сразу

Например, только Python и JS:
```cmd
python collect_data.py --langs python js --max-files 200
```

Все языки разом:
```cmd
python collect_data.py --langs all --max-files 200
```

## Архитектура

Decoder-only Transformer (как GPT-2):
- Token + Positional embeddings
- N блоков с Multi-Head Self-Attention (causal mask) + FeedForward + LayerNorm
- Linear head на словарь (с weight tying)

По умолчанию: 4 слоя, 4 головы, эмбеддинги 192, контекст 128 токенов. Хватает на CPU/слабую GPU.
