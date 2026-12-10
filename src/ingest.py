from pypdf import PdfReader
from pathlib import Path


def load_pdf_pages( pdf_path: str | Path) -> list[dict]:
    reader = PdfReader(pdf_path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text()
        text = (raw_text or "").strip()
        if text:
            pages.append({"page": page_num, "text": text})
    return pages


if __name__ == "__main__":
    res = load_pdf_pages(Path(__file__).resolve().parent.parent/"data/sample.pdf")
    print("有效页数：",len(res))
    if res:
        print("页数：",res[0]["page"])
        print("前200个字符:",res[0]["text"][:200])
    else:
        print("这可能是纯扫描版 PDF")

