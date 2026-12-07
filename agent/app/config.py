"""App settings, read from environment variables.

docker-compose.yml sets these for the container. The defaults below let the app
also start outside Docker (e.g. `uvicorn app.main:app` on your own machine).
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    chat_model: str = "qwen3:4b-instruct"  # default; the web page lets you pick any downloaded model
    embed_model: str = "bge-m3"
    data_dir: str = "./data"
    system_prompt: str = (
        "You are a helpful assistant. Answer in the language of the question. "
        "If the question is in Serbian, answer in Serbian using the Latin script, "
        "and use Serbian words, not Croatian ones."
    )


settings = Settings()
