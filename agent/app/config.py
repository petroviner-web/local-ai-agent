"""App settings, read from environment variables.

docker-compose.yml sets these for the container. The defaults below let the app
also start outside Docker (e.g. `uvicorn app.main:app` on your own machine).
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    whisper_url: str = "http://localhost:9000"   # speech-to-text service
    chat_model: str = "qwen3:4b-instruct"  # default; the web page lets you pick any downloaded model
    embed_model: str = "bge-m3"
    embed_dim: int = 1024                  # length of a bge-m3 vector
    qdrant_collection: str = "knowledge"

    data_dir: Path = Path("./data")        # inbox/ (your files), state/ (catalogue of what is indexed)
    projects_dir: Path = Path("./data/projects")  # your code projects, mounted read-only

    # Knowledge collections: every chunk gets a "collection" label from its path, so a search
    # can stay inside one area (a question about my GPU should not land in "War and Peace").
    # First matching prefix wins; everything else is "moje" (my own files and projects).
    collection_rules: dict[str, str] = {"inbox/library/": "biblioteka", "inbox/quiz/": "kviz"}
    default_collection: str = "moje"

    chunk_size: int = 1000                 # characters per chunk (~200-300 tokens)
    chunk_overlap: int = 150
    media_chunk_chars: int = 400           # transcripts: smaller, speech changes topic quickly
    embed_batch: int = 16                  # chunks sent to the embedding model per request

    # GPU memory budget (4 GB card). RAG uses two models per question; both must stay loaded,
    # otherwise Ollama swaps them on every question and each swap costs 10-200 s.
    chat_gpu_layers: int = 22              # chat model layers on the GPU, the rest on the CPU (-1 = auto)
    embed_num_batch: int = 512             # smaller batch = less GPU memory for bge-m3

    # Phase 3: retrieval-augmented generation
    rag_top_k: int = 5                     # how many chunks go to the model with each question
    rag_min_score: float = 0.40            # weaker matches are left out (cosine similarity)
    rag_history_messages: int = 6          # earlier messages sent along, to keep the prompt small
    rag_excerpt_chars: int = 1500          # one excerpt at most (code chunks can be long)
    rag_context_chars: int = 6000          # all excerpts together (~2000 tokens of the 4096 context)

    # Phase 4: agent with tools
    agent_max_steps: int = 5               # tool rounds before the agent must answer
    agent_auto_search: bool = True         # first search_documents call is automatic (see agent.py)
    agent_auto_search_min_score: float = 0.50  # ...and only added when the best match is at least this good
    agent_search_k: int = 4                # excerpts per search_documents call
    agent_excerpt_chars: int = 700         # excerpts are shortened: several searches must fit in 4096 tokens
    timezone: str = "Europe/Belgrade"

    # MCP: sources never returned to other apps (they may send them to a cloud AI).
    # Comma-separated path prefixes as shown in the Knowledge tab, e.g. MCP_EXCLUDE=inbox/private/,projects/secret/
    mcp_exclude_csv: str = Field("", alias="MCP_EXCLUDE")

    # MCP write tools (index_url, index_folder, add_note): off unless switched on in .env
    mcp_allow_write: bool = False

    # API key for /api, /v1 and /mcp ("Authorization: Bearer <key>"). Empty = no key needed,
    # fine while the ports listen only on 127.0.0.1; required once the agent runs in a cluster
    # or a cloud. Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"
    api_key: str = ""

    @property
    def mcp_exclude(self) -> list[str]:
        return [p.strip() for p in self.mcp_exclude_csv.split(",") if p.strip()]

    system_prompt: str = (
        "You are a helpful assistant. Answer in the language of the question. "
        "If the question is in Serbian, answer in Serbian using the Latin script, "
        "and use Serbian words, not Croatian ones."
    )

    def collection_of(self, source: str) -> str:
        for prefix, name in self.collection_rules.items():
            if source.startswith(prefix):
                return name
        return self.default_collection

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state" / "sources.json"


settings = Settings()
