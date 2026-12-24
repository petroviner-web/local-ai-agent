# Local AI Agent

A private AI assistant that runs entirely on your own computer. You feed it your
documents, code, notes and web pages, and it answers questions about them, in Serbian
or English, with links to the sources it used. No cloud AI service is involved and no
data leaves the machine.

> **Status:** early development. Skeleton done; see the [roadmap](#roadmap).

## How it works

The agent uses **RAG** (Retrieval-Augmented Generation): the language model is not
retrained on your data. Instead, your documents are split into small pieces, each
piece is turned into a vector (an *embedding*) that captures its meaning, and those
vectors are stored in a database. When you ask a question, the most relevant pieces
are found and handed to the model together with your question, so the answer is
grounded in your own material and can cite it.

```mermaid
flowchart LR
    U[Browser: web chat] <--> A[agent<br/>FastAPI, Python]
    A -- embeddings + answers --> O[Ollama<br/>LLM on GPU]
    A -- store / search vectors --> Q[Qdrant<br/>vector DB]
    D[(./data<br/>your files)] --> A
```

| Container | Role |
|-----------|------|
| `ollama` | Runs the chat model and the embedding model locally, on the NVIDIA GPU |
| `qdrant` | Vector database; dashboard at http://localhost:6333/dashboard |
| `whisper` | Speech-to-text (faster-whisper) for audio/video files and the 🎤 button |
| `agent`  | Our code: ingestion, retrieval, the agent loop and the web chat at http://localhost:8000 |

Three ways to use the agent from other programs:

| interface | for | address |
|---|---|---|
| own REST API | the web chat, your scripts | `/api/chat` (NDJSON stream), `/api/search` |
| OpenAI-compatible API | Open WebUI, Continue, LangChain, the `openai` package… | `/v1/models`, `/v1/chat/completions` (model `local-agent`, `local-rag` or `local-chat`) |
| MCP | AI apps that call tools (Claude Code, VS Code…) | `/mcp` |

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="<API_KEY or anything if unset>")
r = client.chat.completions.create(model="local-rag", messages=[{"role": "user", "content": "..."}],
                                   extra_body={"collection": "biblioteka"})
```

For Claude Code: `claude mcp add --transport http local-ai-agent http://localhost:8000/mcp`.
Cloud AI clients send whatever the tools return to their servers; list private sources
in `MCP_EXCLUDE` (see `.env.example`).

The agent code deliberately uses no LLM framework (no LangChain / LlamaIndex): it talks
to Ollama and Qdrant over their plain HTTP APIs, so every step is visible and explainable.

## Requirements

- Docker Desktop (Windows: WSL 2 backend) or Docker Engine with Compose
- An NVIDIA GPU with a recent driver.
  Without a GPU, remove the `deploy:` block of the `ollama` service in
  `docker-compose.yml`; it then runs on the CPU, more slowly.
- About 10 GB of free disk space for models

## Quick start

```bash
cp .env.example .env                 # optional: pick other models
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct   # default chat model
docker compose exec ollama ollama pull bge-m3              # embedding model
docker compose exec ollama ollama pull qwen3:4b            # optional: "thinking" model
```

The `whisper` service downloads the Whisper `large-v3-turbo` model (~1.5 GB) into `data/models`
the first time it transcribes something (or copy an existing faster-whisper model cache there).

To index your own code projects, set `HOST_PROJECTS_DIR` in `.env` (mounted read-only).
Then use the **Knowledge** tab to upload files, add web pages or index a folder, and try the
test search.

Open http://localhost:8000 to chat. Every downloaded chat model appears in the model
picker; pull another one with `ollama pull` and it shows up after a page reload.
Raw status: http://localhost:8000/health.

## Roadmap

- [x] **0–1. Skeleton & models:** Docker Compose with Ollama (GPU), Qdrant and the agent; health check; streamed chat with a model picker (instruct vs thinking models)
- [x] **2. Ingestion:** PDF, Word, Markdown/text, source code and web pages → structure-aware chunks → embeddings → Qdrant; content-hash skipping, secret filtering, background jobs, test search (cross-lingual)
- [x] **3. RAG chat:** question → retrieval (score threshold, follow-up aware) → streamed answer citing [1], [2]… with expandable sources; GPU memory split so the embedding and chat models stay loaded together on a 4 GB card
- [x] **GPU side module (`gpu/`):** the vector search written by hand as a CUDA kernel (naive vs. warp-per-row), ported to **HIP** with hipify + manual warp-size fixes, run on the NVIDIA GPU through HIP's NVIDIA backend: 26× faster than one CPU core on 100k vectors, same top-5 as the CPU, ~117 GB/s memory bandwidth (see [`gpu/README.md`](gpu/README.md))
- [x] **4. Agent:** tool calling loop (search_documents, safe AST calculator, current_datetime, list_sources), steps shown above the answer; measured small-model tool-selection failures and fixed them (few-shot rules, relevance-gated automatic first search, date in the system prompt)
- [x] **5. Evaluation:** fixed 26-question set + runner (`eval/`): answer accuracy, retrieval hit@k/MRR, tool choice, fake citations, latency. Model alone 27% → RAG 85% → agent **26/26**; on questions about the user's documents 6% → 100%. The eval exposed two bugs (context overflow from long code chunks, tool calls written as text), both fixed and re-measured
- [x] **6. Speech (Whisper):** separate `whisper` service (faster-whisper large-v3-turbo, int8, GPU): audio/video indexed with timestamps ("meeting.wav @ 0:32–0:55"), 🎤 voice questions (~3.5 s per question once loaded); chat model, embedding model and Whisper share the 4 GB GPU. Eval on audio questions: one big transcript chunk → 1/4, smaller transcript chunks → 4/4. Full 30-question eval afterwards: agent 29/30, documents still 16/16
- [x] **7. MCP server:** `http://localhost:8000/mcp` (official `mcp` SDK 2.x, Streamable HTTP, stateless) with read-only tools `search_knowledge`, `ask_local_agent`, `list_sources`, `transcribe` for Claude Code, VS Code and other MCP clients; `MCP_EXCLUDE` keeps private sources from cloud clients; DNS-rebinding protection; tested with MCP Inspector
- [x] **MCP write tools (opt-in, `MCP_ALLOW_WRITE=true`):** `index_url` (public pages only, SSRF-checked), `index_folder`, `add_note`, `index_status`; adding only, no deleting over MCP
- [x] **Library & quiz collections:** Wikipedia articles (en + sr, CC BY-SA) on 16 writers and their main works, 500 Open Trivia DB questions; knowledge collections (`moje` / `biblioteka` / `kviz`) filtered inside the vector search, selectable in the chat, test search, API and MCP (`scripts/fetch_library.py`)
- [x] **OpenAI-compatible API + API key:** `/v1/models` and `/v1/chat/completions` (streamed and not), mode chosen by the model name, sources appended to the answer; one shared `API_KEY` (Bearer) guards `/api`, `/v1` and `/mcp`, constant-time comparison, `/` and `/health` stay open for the page and health probes
- [x] **Kubernetes (`k8s/`):** agent (Deployment) and Qdrant (StatefulSet + PVC) in Docker Desktop's kubeadm cluster; Ollama/Whisper stay in Compose on the GPU, reached through selector-less Services + EndpointSlices; startup/liveness/readiness probes (`/livez`, `/readyz`), ConfigMap + Secret (API key mandatory), non-root pod, resource limits, Kustomize; knowledge base moved by Qdrant snapshot (5040 chunks in 7.6 s, no re-indexing). Verified: deleted pod replaced in 2 s; Ollama down → agent not ready but not restarted, back by itself
- [x] **CI (`.github/workflows/ci.yml`):** 88 pytest unit tests (calculator injection attempts, SSRF incl. cloud metadata IP, API key, secret-file filter, chunking, tool-call parsing, eval checks, fine-tuning copies in sync with the agent) + ruff lint; Docker builds, Kustomize + kubeconform, gitleaks and pip-audit in GitHub Actions; Dependabot. The tests immediately found a real bug (`round(pi, 2)` broken by the decimal-comma rule)
- [x] **6. Fine-tuning (`finetune/`, [docs](docs/sr/14-fine-tuning.md)):** distillation with rejection sampling: a 35B teacher (AMD Token Lab) plays the agent on 2,213 tasks built from the public collections only, code checks + an LLM judge keep 1,649; QLoRA (rank 16, 1.00% of the weights, loss on assistant turns only) trains Qwen3 1.7B in 73 min on a free Colab T4; served as a GGUF through Ollama (`local-student:1.7b`). Agent eval on 41 held-out questions: original 1.7B 78% → student **85%** (4B: 98%, but 6× slower on a 4 GB GPU). Gains in tool use and refusals, small losses on library facts; next: simulate the app's automatic first search in the teacher runs
- [ ] **Next:** AWS (IAM + Budgets, ECR, S3 snapshot backup, EC2 with the same manifests)
- [ ] **Later:** user-written test questions, full public-domain texts, optional spoken answers (local TTS)

## Models and licences

| Component | Licence |
|-----------|---------|
| [Ollama](https://github.com/ollama/ollama) | MIT |
| [Qdrant](https://github.com/qdrant/qdrant) | Apache 2.0 |
| [Qwen3 4B Instruct / Thinking](https://ollama.com/library/qwen3) (chat models) | Apache 2.0 |
| [BGE-M3](https://ollama.com/library/bge-m3) (default embedding model) | MIT |
| FastAPI, Uvicorn, HTTPX, Pydantic, python-multipart | MIT / BSD / Apache 2.0 |
| pypdf, python-docx, trafilatura | BSD / MIT / Apache 2.0 |
| Library data (downloaded, not in the repo): Wikipedia articles, Open Trivia DB questions | CC BY-SA 4.0 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (`mcp`) | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper), Whisper large-v3-turbo weights | MIT |
| PyAV, CTranslate2 | BSD / MIT |
| NVIDIA cuBLAS / cuDNN (pip wheels in the `whisper` image) | NVIDIA software licence |
| `gpu/`: [nvidia/cuda](https://hub.docker.com/r/nvidia/cuda) base image | NVIDIA Deep Learning Container License |
| `gpu/`: HIP headers, hipcc, hipify (ROCm 6.4) | MIT |
| Development only: pytest, ruff | MIT |

## Privacy

- All ports are bound to `127.0.0.1`: nothing is reachable from other devices.
- Set `API_KEY` before the agent is reachable from anywhere else (a cluster, a cloud server).
- Your files stay in `./data`, which is excluded from git.

## Documentation

Step-by-step notes on what was built and why (in Serbian) are in [`docs/sr/`](docs/sr/).

## License

Copyright (C) 2026 Stefan Petrović

This project is **dual-licensed**:

1. **Open source: [GNU Affero General Public License v3](LICENSE)** (AGPL-3.0-or-later).
   You can use, study, modify and share the code for free. If you distribute it, or run a
   modified version as a network service (a website, an API, a SaaS product), you must make
   the complete source code of your version available under the same license.
2. **Commercial license:** if you want to use this code in a product or service without
   releasing your own source code under the AGPL, a separate commercial license is available.
   Contact me through my GitHub profile: [@petroviner-web](https://github.com/petroviner-web).

The code is distributed WITHOUT ANY WARRANTY; see the license for details. Models, images and
libraries it uses keep their own licences (see the table above).

**Additional permission under GNU AGPL version 3 section 7:** if you modify this program, or
any covered work, by linking or combining it with NVIDIA CUDA libraries (or a modified
version of those libraries), containing parts covered by the terms of the NVIDIA software
license, the licensor of this program grants you additional permission to convey the
resulting work. (The `gpu/` module and the `whisper` image use CUDA, which is not
GPL-compatible on its own.)

Contributions: by sending a pull request you agree that your contribution may be
distributed under both licenses above.
