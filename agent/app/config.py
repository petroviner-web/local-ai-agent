"""App settings, read from environment variables.

docker-compose.yml sets these for the container. The defaults below let the app
also start outside Docker (e.g. `uvicorn app.main:app` on your own machine).
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    chat_model: str = "qwen3:4b"
    embed_model: str = "bge-m3"
    data_dir: str = "./data"


settings = Settings()
