from ingest import load_pdf_pages
from pathlib import Path


def split_pages_to_chunks(
        pages: list[dict],
        chunk_size: int = 300,
        overlap: int = 50,
) -> list[dict]:
    res = []
    chunk_id = 0
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("非法参数")
    for page in pages:
        start = 0
        text = page["text"]
        while start < len(text):
            chunk = text[start:start + chunk_size].strip()
            if chunk:
                res.append({"chunk_id": chunk_id, "page": page["page"], "text": chunk})
                chunk_id += 1
                if start + chunk_size >= len(text):
                    break
                start += chunk_size - overlap
    return res


if __name__ == "__main__":
    pages = load_pdf_pages(Path(__file__).resolve().parent.parent / "data/sample.pdf")
    res = split_pages_to_chunks(pages)
    print("总块数：", len(res))
    print("页码；", res[0]["page"])
    print("内容：", res[0]["text"])
    print("页码；", res[1]["page"])
    print("内容：", res[1]["text"])
    print([c["chunk_id"] for c in res])
