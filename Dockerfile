FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt pyproject.toml README.md SUBMISSION.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir --no-deps .

CMD ["sh", "-c", "pytest -v && python -m voice_safety.cli run-all"]
