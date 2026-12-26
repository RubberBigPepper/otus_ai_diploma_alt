# Поиск по документам института

На хосте выполните `ollama pull qwen3:8b`. Для Windows задайте в PowerShell `[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','16384','User')` и полностью перезапустите Ollama. На Linux: `OLLAMA_HOST=0.0.0.0 OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. Проверьте контекст после запроса через `ollama ps`.

Из корня запустите `docker compose up --build`. После изменения docs выполните `docker compose restart api`. Журнал: logs/queries.jsonl.

```powershell
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType 'text/plain; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes('Чем занимается институт?'))
```

Другой пример: «Какие лаборатории есть в институте?»

Локально без Docker: Python 3.12, `pip install -r requirements.txt ruff`, `python -m uvicorn app:app`. Остановите API перед замерами. Выполните `python eval/run.py --baseline`, затем `python compare.py simple bm25 lemma pairs`. Проверяющая программа сама запускает прокси 11500. Для ручного замера в Docker запустите python eval/proxy.py, задайте LLM_BASE_URL=http://host.docker.internal:11500/v1 и SEARCH=lemma перед compose up, затем `python eval/run.py --name lemma`.

Проверки: `python -m unittest`, `python -m ruff check app.py compare.py test_app.py`.
