# Демонстрация работы

Все примеры ниже получены реальной замороженной сетью и проверены shakespearelang 1.0.0 при подготовке пакета. Это выбранные учебные демонстрации, а не новая слепая оценка качества. Веса не изменялись.

Откройте терминал в корне пакета. После установки зависимостей выполните:

```bash
bash run.sh tests/delivery_acceptance.py --output results/classroom_check.json
bash run.sh translate.py --direction to-spl --text 'Set the value to 4, add 3, then print it.' --output examples/demo.spl
bash run.sh execution.py examples/demo.spl
bash run.sh translate.py --direction from-spl --input examples/demo.spl --output examples/demo_reverse.txt
bash run.sh raw_inference.py --direction to-spl --text 'Set the value to 4, add 3, then print it.'
```

Покажите различие между сырыми арифметическими репликами сети и фиксированной оболочкой пьесы. Затем покажите `trace: [4, 7]`, вывод `7`, проверку SET 4 и ADD 3 и обратный английский текст. При отсутствии GPU используйте `CUDA_VISIBLE_DEVICES=-1` перед `bash`.

## Реальный отказ

```bash
bash run.sh translate.py --direction from-spl --input examples/failure.spl --output examples/failure_reverse.txt
```

Эта команда должна завершиться с ненулевым кодом. В первом историческом примере strict_tree из запечатанного набора правильные операции — SET 15, SUB -16, результат 31. Сеть выдала `set the value to -15, subtract -16, then print it.`, то есть неверно определила знак начальной константы сложного вложенного выражения. Такой ответ даёт состояния [-15, 1] вместо [15, 31]. Проверка отклоняет перевод и сохраняет первый ответ; правильный ответ правилами не подставляется. Исходный SPL действительно исполняется с результатом 31.

Откройте examples/failure_original_record.json и failure_reverse.txt.raw.json. Синтаксически допустимая программа и корректный интерпретатор не гарантируют верного обратного нейронного перевода. Результат 169/500 отражает это ограничение. Конкретный внутренний механизм ошибки по одному примеру установить нельзя; наблюдаемая ошибка касается знака операнда.

## Материалы для проверки

В каждой группе сохранены фактический SPL, английский ответ, ожидаемые операции, промежуточные значения, stdout интерпретатора и статус проверки. Полный машинный протокол: results/delivery_acceptance.json. Внешние результаты после распаковки ZIP находятся рядом с итоговым FINAL_SUBMISSION_REPORT.md. Во время защиты можно показать шесть групп ниже.

## example1

Английский вход:
```text
Print the number 5.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are the product of a hero and the sum of a hero and a big big hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
print the number 5.
```
Операции: `[["P", 5, null]]`; состояния: `[5]`; вывод интерпретатора: `5`; проверка: **пройдена**.

## example2

Английский вход:
```text
Print the sum of 4 and 3.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are the sum of the product of a hero and a big big hero and the product of a hero and the sum of a hero and a big hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
print the sum of 4 and 3.
```
Операции: `[["A", 4, 3]]`; состояния: `[7]`; вывод интерпретатора: `7`; проверка: **пройдена**.

## example3

Английский вход:
```text
Print the difference between 9 and 2.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are the difference between the product of a hero and the sum of a hero and a big big big hero and the product of a hero and a big hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
print the difference between 9 and 2.
```
Операции: `[["D", 9, 2]]`; состояния: `[7]`; вывод интерпретатора: `7`; проверка: **пройдена**.

## example4

Английский вход:
```text
Set the value to 4, add 3, then print it.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are a big big hero. you are the sum of yourself and the sum of a hero and a big hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
set the value to 4, add 3, then print it.
```
Операции: `[["SET", 4], ["ADD", 3]]`; состояния: `[4, 7]`; вывод интерпретатора: `7`; проверка: **пройдена**.

## example5

Английский вход:
```text
Set the value to 4, add 3, subtract 2, then print it.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are a big big hero. you are the sum of yourself and the sum of a hero and a big hero. you are the difference between yourself and a big hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
set the value to 4, add 3, subtract 2, then print it.
```
Операции: `[["SET", 4], ["ADD", 3], ["SUB", 2]]`; состояния: `[4, 7, 5]`; вывод интерпретатора: `5`; проверка: **пройдена**.

## example6

Английский вход:
```text
Set the value to 4, add 3, subtract 2, add 1, then print it.
```
SPL, полученный сетью с фиксированной оболочкой:
```text
A modest calculation.

Romeo, a speaker.
Juliet, a listener.

Act I: A calculation.
Scene I: The result.

[Enter Romeo and Juliet]

Romeo:
you are a big big hero. you are the sum of yourself and the sum of a hero and a big hero. you are the difference between yourself and a big hero. you are the sum of yourself and a hero. open your heart.

[Exeunt]

```
Обратный ответ сети:
```text
set the value to 4, add 3, subtract 2, add 1, then print it.
```
Операции: `[["SET", 4], ["ADD", 3], ["SUB", 2], ["ADD", 1]]`; состояния: `[4, 7, 5, 6]`; вывод интерпретатора: `6`; проверка: **пройдена**.
