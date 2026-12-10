from retriever import search, build_index
import httpx
import os
from dotenv import load_dotenv
from chunker import split_pages_to_chunks
from ingest import load_pdf_pages
from pathlib import Path


def build_context(hits: list[dict]) -> str:
    parts = []
    for idx, hit in enumerate(hits, start=1):
        part = f"[资料{idx} | 第{hit['page']}页]\n{hit['text']}"
        parts.append(part)
    return "\n\n".join(parts)


def ask_llm(query: str, context: str, api_key: str) -> str:
    sys_prompt = """你是考古文献问答助手，请严格遵守下面三条规则：
1. 只能根据提供的考古文献参考资料作答，禁止凭空编造内容；
2. 每个关键结论后面必须标注来源页码，格式示例：[第1页]；
3. 如果参考资料里找不到对应的答案，必须直接回答：根据现有检索到的文献片段无法确定。"""

    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": f"参考资料：\n{context}\n\n用户问题：{query}"
        }
    ]
    payload = {
        "model": "glm-4-flash",
        "messages": messages
    }

    response = httpx.post(
        url,
        headers=headers,
        json=payload,
        timeout=30
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def answer_question(query: str, index: list[dict], api_key: str, top_k: int = 5) -> dict:
    res = []
    chunks = search(query, index, api_key, top_k=top_k)
    context = build_context(chunks)
    answer = ask_llm(query, context, api_key)
    return {"answer": answer, "sources": chunks}


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")
    if api_key is None:
        raise RuntimeError("没有读取到 ZHIPU_API_KEY，请检查 .env 文件！")
    raw_pdf = load_pdf_pages(Path(__file__).resolve().parent.parent / "data/sample.pdf")
    chunks = split_pages_to_chunks(raw_pdf)
    index = build_index(chunks, api_key, Path(__file__).resolve().parent.parent / "data/index.json")

    while True:
        query = input("\n请输入问题（输入 q 退出）：")
        if query == "q":
            break
        answer = answer_question(query, index, api_key)
        print(answer["answer"])
        page_list = sorted({item["page"] for item in answer["sources"]})
        print(f"\n参考页码：{page_list}")
