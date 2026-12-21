FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
RUN useradd --create-home app
USER app
# Mount the exported model at /model (see README).
ENV LAHJA_MODEL=/model
EXPOSE 8000
CMD ["uvicorn", "lahja.api:app", "--host", "0.0.0.0", "--port", "8000"]
