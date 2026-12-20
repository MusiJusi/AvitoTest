# Максимальная цена покупателя в диалоге Авито

Текущий результат — **0,89552 Macro-F1 на val**. Ансамбль RuModernBERT-base и ruRoBERTa-large одновременно извлекает фрагменты и сравнивает предложенные цены с NONE. На пяти фолдах очищенного train при пороге 0 получили 0,88044. Единый порог −0,5 для val выбран по train. Повторный запуск из сохранённых моделей воспроизвёл CSV побайтово. Ответ для test подготовлен локально, оценка Stepik неизвестна.

- [Этап 6. Обновлённый план проверки QLoRA и критерии выбора модели](reports/plan6.md)
- [Этап 6. Реализация и проверки первого пилота Qwen](reports/qpilot6.md)
- [Этап 6. Результаты QLoRA и ансамбля, анализ ошибок](reports/stage6.md)
- [Этап 6. Подготовка предварительной отправки Stepik](reports/submission6.md)
- [Обзор открытых решений GitHub, результатов Stepik и кода](reports/github6.md)
- [Этап 5. Что показала вложенная проверка на первом фолде](reports/stage5.md)
- [Протокол, параметры и запуск пилота](reports/pilot-protocol.md) · [Таблицы](reports/pilot5.md)
- [Оценка резерва качества и план вложенной проверки](reports/plan5.md)
- [Oracle-анализ на сохранённых OOF](reports/oracle5.md)
- [Этап 4. Итоговый выбор, надёжность и ошибки](reports/stage4.md)
- [Протокол, публичные решения и гипотезы](reports/protocol4.md)
- [Сравнение девяти вариантов на пяти фолдах](reports/cv4.md)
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

## Этап 4. Русскоязычные энкодеры и выбор цены

Понадобятся Python 3.14 и окружение из `requirements-gpu.txt` (см. выше). Проверено на RTX 5070 Ti Laptop с 12 ГБ. Из сети скачиваются только публичные файлы предобученных энкодеров. Веса и любые файлы с фрагментами диалогов остаются в игнорируемом Git каталоге `artifacts/`. Команды выполняются из корня проекта в PowerShell. Достаточно исходных train и val, результаты ранних этапов нужны только для дополнительных сравнений.

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m price.fetch_encoders modern
& $py -m price.fetch_encoders large
& $py -m unittest discover -s tests
& $py -m price.strong modern --folds 1 2 3 4 5 --save --predict-val
& $py -m price.strong large --folds 1 2 3 4 5 --save --predict-val
& $py -m price.compare --full modern-joint-384-seed42 --partner large-joint-384-seed42 --out reports/cv4.md
& $py -m price.compare --full modern-joint-384-seed42 --partner large-joint-384-seed42 --out reports/cv4.md --with-val
```

Для пилотного запуска укажите `--folds 1`. Остальные фолды можно запустить с `--folds 2 3 4 5` при тех же настройках. Обучение перезаписывает оценки этих фолдов. Используйте неизменные версии входов и кода для всего прогона. Флаг `--predict-val` сохраняет оценки без подсчёта метрики. Команда `compare` выбирает модель и порог на train, записывает их в `artifacts/strong/combined/recipe.json`. Флаг `--with-val` включает оценку выбранной модели. При наличии `artifacts/minilm/Mix25-val.csv` из этапа 3 в отчёт также входят парные сравнения с предыдущим решением.

Дополнительные эксперименты для воспроизведения [пилотов](reports/pilots4.md) и [проверки границ](reports/coverage4.md) требуют MiniLM в `artifacts/backbone` из этапа 3.

```powershell
& $py -m price.compare --coverage mini modern large --out reports/coverage4.md
& $py -m price.strong mini
& $py -m price.strong modern --task qa --save --predict-val
& $py -m price.compare --pilots mini-joint-384-seed42 modern-joint-384-seed42 modern-qa-384-seed42 large-joint-384-seed42 --out reports/pilots4.md
```

Получение CSV из сохранённых моделей без обучения выполняется локально. Нужны каталоги энкодеров с конфигами и токенизаторами, файлы фолдов `*.safetensors`, их метаданные в `fold*-e3.json` и `recipe.json`. Для проверки на val флаг `--labeled` позволяет прочитать разметку и удаляет её до токенизации. Команда требует нового имени выходного файла.

```powershell
& $py -m price.predict_strong val.csv artifacts/strong/replay.csv --labeled
& $py -m price.metric val.csv artifacts/strong/replay.csv
```

Для будущей подготовки ответа после выбора окончательного решения предусмотрены команды

```powershell
& $py -m price.predict_strong test.csv answer.csv
& $py -m price.metric test.csv answer.csv --check-only
```

## Qwen и ансамбли

Постановка выбора из списка кандидатов, QLoRA и прямое извлечение исследованы на первом внешнем фолде. [Методология](reports/qpilot6.md), [результаты](reports/stage6.md), [воспроизведение отправки](reports/submission6.md). По сообщению пользователя, отправка из Q1, Q2 и ансамбля русскоязычных энкодеров получила 0,92113 на Stepik.

Финальная итерация использует сохранённые OOF-прогнозы пяти фолдов каждого энкодера и отдельный классификатор наличия цены. Порядок экспериментов, фиксированные правила выбора и команды запуска приведены в [плане этапа 7](reports/plan7.md).

## Проверка будущих предсказаний

```powershell
python -m price.metric val.csv val_predictions.csv
python -m price.metric test.csv answer.csv --check-only
```

Эти команды требуют уже созданных предсказаний. Формат — CSV UTF-8 с запятой и заголовком `chat_id,target_price`, ровно одна строка на каждый исходный ID. Порядок произвольный. Писать через `csv.writer` с `newline=""`, чтобы запятые внутри цены экранировались. Проверка отклоняет дубли, несовпадение ID, пустые поля и неверный регистр специального ответа. Режим `--check-only` проверяет формат и состав ID, качество на закрытом тесте неизвестно.

Для каждой из четырёх вертикалей считаются число предсказанных цен P, число эталонных цен T и число точных совпадений цен C. **F1 = 2C / (P + T)**. Два `NONE` не меняют счётчики. Несовпадающие цены увеличивают P и T. Итог — среднее четырёх F1 с весами по 25%. Сравнение посимвольное после чтения CSV, без нормализации. При нулевом знаменателе локальная реализация сообщает об ошибке, чтобы не скрыть некорректный разрез. В официальных данных положительные примеры гарантированы в каждой вертикали теста.

По условию Stepik разрешает до семи отправок ответа и одну отправку ссылки на репозиторий. На этом этапе ничего не отправлялось.
