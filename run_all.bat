@echo off
chcp 65001 > nul
echo === MiniCoderGPT: полный пайплайн ===
echo.

echo [1/5] Установка зависимостей...
pip install -q -r requirements.txt
if errorlevel 1 goto error

echo.
echo [2/5] Обучение токенизатора (BPE + спецтокены чата)...
python tokenizer.py
if errorlevel 1 goto error

echo.
echo [3/5] Pretrain на коде (3 эпохи)...
python train.py --epochs 3
if errorlevel 1 goto error

echo.
echo [4/5] Fine-tune на диалогах (8 эпох)...
python train_chat.py --epochs 8
if errorlevel 1 goto error

echo.
echo [5/5] Тест: один вопрос ассистенту...
python chat.py --once "Напиши функцию для вычисления факториала."
echo.
echo === Готово! ===
echo Запусти интерактивный чат: python chat.py
echo Дообучить на коде:         python train.py
echo Дообучить на диалогах:     python train_chat.py
goto :eof

:error
echo.
echo !!! Ошибка на одном из шагов
exit /b 1
