# Данные об обучении

Модель: `models/spl_translator_stage3_1.keras`.
SHA-256: `f316c53e033d266dfd71bf4e1862ade398276ba20ae99c995852057409a3545a`.

Сеть содержит 406765 параметров. Обычная ветвь `training/train.py` задаёт seed, вызывает `model.build`, компилирует сеть и запускает `fit`; ветвь `--resume` предназначена для собственного checkpoint. Запись исходного эксперимента указывает `resumed=false`.

Подтверждающие файлы в `results/original/`:

| Файл | Содержание |
| --- | --- |
| logs/initialization.json | Случайная инициализация, seed, начальный хеш весов и версии |
| logs/environment.json | Python и библиотеки исходной среды |
| logs/candidate_history.csv | Потери и метрики по 42 эпохам |
| logs/candidate_training.json | Размеры данных, 42 эпохи, лучшая эпоха 28 и val_loss |
| reports/training_curves.png | График исходной истории обучения |
| models/freeze.json, models/final_freeze.json | Исторические записи замораживания и хеши |
| logs/stage3_1_metrics.json | Сохранённые оценки обученной модели, включая ошибки |
| logs/random_metrics.json, logs/disabled_metrics.json | Контрольные сравнения |

![История обучения](results/original/reports/training_curves.png)

Исторические хеши относятся к файлам на момент эксперимента. Текущий состав пакета проверяется по SHA256SUMS.txt; текущие веса, словарь и основные модули — по results/release_identity.json. Значения метрик при упаковке не пересчитывались. Инструкции по повторному обучению находятся в readme.txt.
