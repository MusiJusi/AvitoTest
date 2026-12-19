# Максимальная цена покупателя в диалоге Авито

Текущий лучший результат — **0,83764 macro-F1 на val**. Сочетаем оценки MiniLM (25%) и ансамбля логистической регрессии с LightGBM (75%). На пяти фолдах очищенного train при фиксированном пороге 0,35 получили 0,82167. Это исследовательская оценка после сравнения весов. Файл для сдачи пока не готовился.

- [MiniLM, сравнение весов и прямое извлечение границ](reports/stage3.md)
- [Таблицы третьего этапа](reports/stage3-tables.md)
- [Как устроены модели, оценка и разбор ошибок](reports/stage2.md)
- [Таблицы второго этапа](reports/stage2-tables.md)
- [Выводы, примеры ошибок и план экспериментов](reports/research.md)
- [Все рассчитанные таблицы и контрольные суммы](reports/tables.md)
- [Журнал экспериментов](EXPERIMENTS.md)

## Задача

Вернуть самую высокую цену, которую покупатель предложил или назвал приемлемой, включая бюджет и верхнюю границу диапазона. Отказ продавца не отменяет предложение. Цена продавца сама по себе, размер скидки, доставка и доплата за обмен не подходят. Если покупатель не назвал подходящую цену, вернуть `NONE`.

Порядок сообщений задан массивом JSON. `side=false` означает покупателя, `side=true` — продавца. Ответ сохраняет исходные символы, регистр, внутренние пробелы, суффиксы и валюту. Внешние слова и вопросительный знак исключаются. Так, из «За 12,5к заберу?» нужен фрагмент `12,5к`.

## Локальный запуск

Проверено на Python 3.14.6 под Windows 11. Запускать из каталога проекта. Положить сюда исходные `train.csv`, `val.csv`, `test.csv` либо передать путь к каталогу через `--data`. В PowerShell можно использовать интерпретатор окружения напрямую.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m price.eda
.venv\Scripts\python.exe -m price.stage2 --with-val
.venv\Scripts\python.exe -m price.metric val.csv artifacts/val_predictions.csv
```

`price.eda` проверяет три файла и пересоздаёт `reports/tables.md`. Для этого шага и метрики достаточно стандартной библиотеки. `price.stage2` читает train и val, пересоздаёт `reports/stage2-tables.md` и с флагом `--with-val` сохраняет локальные прогнозы для val. Без него выполняется только кросс-валидация, при очистке train из val используются ID и тексты для исключения пересечений. Обе команды поддерживают `--out` для записи отчёта в другой файл. Параметры бутстрэпа зафиксированы в `price/diagnostics.py`.

Данные и предсказания исключены через `.gitignore`. Не публикуйте исходные CSV, логи с сообщениями или ноутбуки с выводом переписок.

## Третий этап на GPU

Проверено на RTX 5070 Ti Laptop с BF16. Для CPU-экспериментов достаточно предыдущего раздела. Дополнительные пакеты и публичные веса можно подготовить один раз. Веса загружаются по фиксированной ревизии без обращения к CSV. Для уже подготовленного компьютера повторная загрузка не нужна.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; from price.windows import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, local_dir='artifacts/backbone', allow_patterns=['config.json','model.safetensors','tokenizer.json'])"
```

Для подготовленного таким образом каталога выполнить следующие команды.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m price.neural --model artifacts/backbone --smoke
.venv\Scripts\python.exe -m price.alignment --model artifacts/backbone
.venv\Scripts\python.exe -m price.neural --model artifacts/backbone
.venv\Scripts\python.exe -m price.stage3 --with-val
.venv\Scripts\python.exe -m price.metric val.csv artifacts/minilm/Mix25-val.csv
.venv\Scripts\python.exe -m price.qa --model artifacts/backbone --fold 1
```

Если ревизия уже есть в стандартном кеше Hugging Face, можно опустить `--model artifacts/backbone`. Обучение и анализ работают локально. `price.neural` записывает оценки по фолдам в `artifacts/minilm`, а `price.stage3` заново обучает классические модели и строит таблицы. Файлы оценок зависят от порядка строк и версии генератора. После изменений данных, кода кандидатов или энкодера нужно пересоздать все пять файлов одним запуском. Последняя команда запускает отдельную пробу прямого извлечения границ.

## Проверка будущих предсказаний

```powershell
python -m price.metric val.csv val_predictions.csv
python -m price.metric test.csv answer.csv --check-only
```

Эти команды требуют уже созданных предсказаний. Формат — CSV UTF-8 с запятой и заголовком `chat_id,target_price`, ровно одна строка на каждый исходный ID. Порядок произвольный. Писать через `csv.writer` с `newline=""`, чтобы запятые внутри цены экранировались. Проверка отклоняет дубли, несовпадение ID, пустые поля и неверный регистр специального ответа. Режим `--check-only` проверяет формат и состав ID, качество на закрытом тесте неизвестно.

Для каждой из четырёх вертикалей считаются число предсказанных цен P, число эталонных цен T и число точных совпадений цен C. **F1 = 2C / (P + T)**. Два `NONE` не меняют счётчики. Несовпадающие цены увеличивают P и T. Итог — среднее четырёх F1 с весами по 25%. Сравнение посимвольное после чтения CSV, без нормализации. При нулевом знаменателе локальная реализация сообщает об ошибке, чтобы не скрыть некорректный разрез. В официальных данных положительные примеры гарантированы в каждой вертикали теста.

По условию Stepik разрешает до семи отправок ответа и одну отправку ссылки на репозиторий. На этом этапе ничего не отправлялось.
