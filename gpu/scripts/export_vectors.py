"""Export the real vectors from Qdrant (and embed a few questions) for the GPU benchmark.

Writes to the output folder:
  vectors.f32   every chunk vector of the knowledge base   (int32 n, int32 d, n*d float32)
  labels.txt    one line per vector: source and location, so results are readable
  queries.f32   embeddings of the sample questions below (made with bge-m3, like in RAG)

Standard library only, so it runs in the GPU container without extra packages.
Usage: python3 export_vectors.py /data   (inside the compose network: qdrant:6333, ollama:11434)
"""

import json
import os
import struct
import sys
import urllib.request

QDRANT = os.environ.get("QDRANT_URL", "http://qdrant:6333")
OLLAMA = os.environ.get("OLLAMA_URL", "http://ollama:11434")
COLLECTION = "knowledge"
QUESTIONS = [
    "Zašto su portovi vezani za 127.0.0.1?",
    "Koliko tokena u sekundi radi model na GTX 1650?",
    "Why do we split documents into overlapping chunks?",
    "Kako se preskaču fajlovi koji se nisu promenili?",
]


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def write_matrix(path: str, rows: list[list[float]]) -> None:
    n, d = len(rows), len(rows[0])
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", n, d))
        for row in rows:
            f.write(struct.pack(f"<{d}f", *row))


def label(payload: dict) -> str:
    where = ""
    if payload.get("page"):
        where = f" p.{payload['page']}"
    elif payload.get("start_line"):
        where = f" L{payload['start_line']}-{payload['end_line']}"
    elif payload.get("section"):
        where = f" § {payload['section']}"
    return f"{payload.get('source', '?')}{where}".replace("\n", " ")


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    vectors, labels, offset = [], [], None
    while True:   # "scroll" = page through every point of the collection
        body = {"limit": 256, "with_vector": True, "with_payload": True}
        if offset is not None:
            body["offset"] = offset
        page = post(f"{QDRANT}/collections/{COLLECTION}/points/scroll", body)["result"]
        for p in page["points"]:
            vectors.append(p["vector"])
            labels.append(label(p["payload"]))
        offset = page.get("next_page_offset")
        if offset is None:
            break

    write_matrix(os.path.join(out_dir, "vectors.f32"), vectors)
    with open(os.path.join(out_dir, "labels.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(labels) + "\n")

    emb = post(f"{OLLAMA}/api/embed", {"model": "bge-m3", "input": QUESTIONS, "options": {"num_batch": 512}})
    write_matrix(os.path.join(out_dir, "queries.f32"), emb["embeddings"])
    print(f"exported {len(vectors)} vectors of {len(vectors[0])} dims and {len(QUESTIONS)} queries to {out_dir}")
    print(f"first query: {QUESTIONS[0]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
