FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY copilot ./copilot
COPY data ./data
COPY evals ./evals
RUN pip install --no-cache-dir -e . && python -m data.seed data/warehouse.duckdb
ENV PORT=8080
CMD ["python", "-m", "copilot.server"]
