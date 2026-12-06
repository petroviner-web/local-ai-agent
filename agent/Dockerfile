# Image for our own agent app.
# "slim" = small Debian base with Python, without compilers and docs we do not need.
FROM python:3.12-slim

# Do not write .pyc files and print logs immediately (no buffering), so `docker compose logs` is live.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# Install dependencies first: Docker caches this layer, so changing our code
# does not reinstall every package on each rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as a normal user, not root: if the app is ever compromised, it has fewer rights.
RUN useradd --create-home --uid 1000 agent
USER agent

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
