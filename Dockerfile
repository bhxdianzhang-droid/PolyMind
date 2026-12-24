FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml requirements.txt LICENSE ./
COPY polymind ./polymind
COPY baselines ./baselines
COPY scripts ./scripts
COPY configs ./configs
COPY data/samples ./data/samples
COPY docs ./docs

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

CMD ["polymind-serve", "--backend", "deepseek-flash", "--method", "polymind", "--host", "0.0.0.0", "--port", "8080"]
