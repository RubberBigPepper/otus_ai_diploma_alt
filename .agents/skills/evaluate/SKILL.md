---
name: evaluate
description: Измерить RAG и сравнить с предыдущим прогоном
---
При свободном порте 8000 запусти `python compare.py lemma` (подставь выбранный SEARCH). Сопоставь summary последнего и предыдущего JSON из eval_results, выведи изменения четырёх показателей и ID улучшений и регрессий из вывода команды. Проверь error, logged и ненулевые токены. Сверь ошибки с первыми пятью found из logs/queries.jsonl. Сохрани JSON в git.
