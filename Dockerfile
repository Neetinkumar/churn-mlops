FROM python:3.12-slim

WORKDIR /app

# Install dependencies first: this layer is cached until requirements-api.txt changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Then the code (changes often, so it comes last)
COPY params.yaml .
COPY src/__init__.py src/__init__.py
COPY src/api/ src/api/

# Don't run as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
# MLflow credentials are NOT baked in. Pass them at run time with --env-file.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
