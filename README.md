# Поиск по документам института

На хосте выполните `ollama pull qwen3:8b`. Для Windows задайте в PowerShell `[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','16384','User')` и полностью перезапустите Ollama. На Linux: `OLLAMA_HOST=0.0.0.0 OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. Проверьте контекст после запроса через `ollama ps`.

Из корня запустите `docker compose up --build`. После изменения docs выполните `docker compose restart api`. Журнал: logs/queries.jsonl.

Откройте [http://localhost:8000](http://localhost:8000), введите свой вопрос и нажмите «Задать вопрос». Под ответом отображается время извлечения запроса и поиска, время вызова модели, количество входных и выходных токенов и их сумма. Скорость — выходные токены, делённые на время полного вызова модели, включая обработку контекста. Если API модели не передал `usage`, токены и скорость показываются как недоступные. `POST /ask` по-прежнему возвращает `text/plain`; метрики доступны в заголовках `X-RAG-*` и в поле `metrics` журнала.

В `Dockerfile` заданы значения по умолчанию `LLM_BASE_URL=http://host.docker.internal:11434/v1` и `LLM_MODEL=qwen3:8b`. При запуске через Compose проверяющий может переопределить их без пересборки:

```powershell
$env:LLM_BASE_URL = 'http://host.docker.internal:11500/v1'
$env:LLM_MODEL = 'qwen3:8b'
docker compose up
```

Если порт 8000 занят, задайте `$env:API_PORT = '18000'` перед запуском и используйте этот порт в URL запроса.

```powershell
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType 'text/plain; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes('Чем занимается институт?'))
```

Другой пример: «Какие лаборатории есть в институте?»

Локально без Docker: Python 3.12, `pip install -r requirements.txt ruff`, `python -m uvicorn app:app`. Остановите API перед замерами. Выполните `python eval/run.py --baseline`, затем `python compare.py simple bm25 lemma pairs`. Проверяющая программа сама запускает прокси 11500. Для ручного замера в Docker запустите python eval/proxy.py, задайте LLM_BASE_URL=http://host.docker.internal:11500/v1 и SEARCH=lemma перед compose up, затем `python eval/run.py --name lemma`.

Проверки: `python -m unittest`, `python -m ruff check app.py compare.py test_app.py`.

Для медленного хоста: `python -u benchmark.py --docker` поднимает отдельную Ollama на 11439 с контекстом 16384, прокси на 11500 и запускает API через Compose на 18002. Все три порта должны быть свободны. Сначала проверяются варианты API, затем grep партиями по три вопроса. Полные прогоны API и успешно записанные партии grep при повторном запуске не пересчитываются. При уже запущенном прокси отдельный вариант проверяется командой `python compare.py --docker lemma`. Не запускайте штатные замеры одновременно через один прокси: счётчик токенов общий. `python summarize.py` строит таблицу из имеющихся JSON и показывает, на каких вопросах `lemma` выиграл и проиграл. Для grep по партиям медиана считается по отдельным вопросам, среднее число токенов — взвешенное по размеру партии (из округлённых значений).
