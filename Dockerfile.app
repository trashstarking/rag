FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml /srv/pyproject.toml
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir --retries 5 -e ".[dev]"

RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

COPY configs /srv/configs
COPY data /srv/data
COPY app /srv/app
COPY tests /srv/tests
COPY eval /srv/eval

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
