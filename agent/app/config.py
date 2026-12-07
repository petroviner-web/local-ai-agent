"""App settings, read from environment variables.

docker-compose.yml sets these for the container. The defaults below let the app
also start outside Docker (e.g. `uvicorn app.main:app` on your own machine).
"""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    chat_model: str = "qwen3:4b-instruct"  # default; the web page lets you pick any downloaded model
    embed_model: str = "bge-m3"
    embed_dim: int = 1024                  # length of a bge-m3 vector
    qdrant_collection: str = "knowledge"

    data_dir: Path = Path("./data")        # inbox/ (your files), state/ (catalogue of what is indexed)
    projects_dir: Path = Path("./data/projects")  # your code projects, mounted read-only

    chunk_size: int = 1000                 # characters per chunk (~200-300 tokens)
    chunk_overlap: int = 150
    embed_batch: int = 16                  # chunks sent to the embedding model per request

    system_prompt: str = (
        "You are a helpful assistant. Answer in the language of the question. "
        "If the question is in Serbian, answer in Serbian using the Latin script, "
        "and use Serbian words, not Croatian ones."
    )

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state" / "sources.json"


settings = Settings()
