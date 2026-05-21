@echo off
chcp 65001 > nul
echo === MiniCoderGPT: полный пайплайн ===
echo.

echo [1/4] Установка зависимостей...
pip install -q -r requirements.txt
if errorlevel 1 goto error

echo.
echo [2/4] Обучение токенизатора (BPE)...
python tokenizer.py
if errorlevel 1 goto error

echo.
echo [3/4] Тренировка модели (3 эпохи)...
python train.py --epochs 3
if errorlevel 1 goto error

echo.
echo [4/4] Генерация примера...
python generate.py --prompt "def factorial(" --tokens 80 --temp 0.7
echo.
echo === Готово! ===
echo Чтобы дообучить: python train.py
echo Чтобы сгенерировать: python generate.py --prompt "твой код"
goto :eof

:error
echo.
echo !!! Ошибка на одном из шагов
exit /b 1
