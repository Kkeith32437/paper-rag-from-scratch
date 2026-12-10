import httpx
import numpy as np
from pathlib import Path
import json
import os
from dotenv import load_dotenv
from ingest import load_pdf_pages
from chunker import split_pages_to_chunks


def get_embedding(text: str, api_key: str) -> list[float]:
    response = httpx.post(
        url="https://open.bigmodel.cn/api/paas/v4/embeddings",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "embedding-2", "input": text},
        timeout=15
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    sim = dot / (norm_a * norm_b)
    return float(sim)


def build_index(chunks: list[dict], api_key: str, cache_path: Path) -> list[dict]:
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    index = []
    total = len(chunks)
    for chunk in chunks:
        print(f"正在向量化 {chunk['chunk_id'] + 1}/{total}")
        vec = get_embedding(chunk["text"], api_key)
        index.append({**chunk, "vec": vec})
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    return index


def search(query: str, index: list[dict], api_key: str, top_k: int = 3) -> list[dict]:
    query_vec = get_embedding(query, api_key)
    res = []
    for chunk in index:
        score = cosine_similarity(chunk["vec"], query_vec)
        res.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": score,
        })
    res.sort(key=lambda x: x["score"], reverse=True)
    return res[:top_k]


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")
    raw_pdf = load_pdf_pages(Path(__file__).resolve().parent.parent / "data/sample.pdf")
    chunks = split_pages_to_chunks(raw_pdf)
    index = build_index(chunks, api_key, Path(__file__).resolve().parent.parent / "data/index.json")
    search = search("通义坊遗址一共出土了多少件遗物？主要有哪些类型？", index, api_key)
    for chunk in search:
        print("score", round(chunk["score"], 4))
        print("page:", chunk["page"])
        print("text:", chunk["text"][:120])
