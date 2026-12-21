"""Deterministic HTTP fixture for the disposable V3 stack. Never used by the app."""
from io import BytesIO
from base64 import b64decode
from uuid import uuid4
from zipfile import ZipFile

from fastapi import FastAPI, Request, Response
import pymupdf

app = FastAPI()
heading = "EMW-240 sensor calibration"
paragraph = "EMW-240 captures a 250 Hz reference signal for the calibration procedure."
sections = (
    ("Signal acquisition", "Record the start time and confirm that the reference sensor is connected."),
    ("Calibration review", "Review the trace and compare the recorded interval with the reference."),
)
tasks = set()
embedding_calls = 0
model_calls = {capability: {"verify": 0, "business": 0} for capability in ("chat", "vlm_caption", "embedding", "reranker")}

with pymupdf.open() as document:
    page = document.new_page()
    page.insert_text((45, 60), heading, fontsize=16)
    page.insert_text((45, 90), paragraph)
    page.draw_rect(pymupdf.Rect(48, 108, 103, 136), fill=(.1, .4, .8))
    for row, (title, body) in enumerate(sections):
        y = 170 + 55 * row
        page.insert_text((45, y), title, fontsize=14)
        page.insert_text((45, y + 24), body)
    pdf = document.tobytes()
    image = page.get_pixmap(clip=pymupdf.Rect(40, 96, 115, 146)).tobytes("png")

with BytesIO() as buffer:
    with ZipFile(buffer, "w") as archive:
        markdown = f"# {heading}\n\n{paragraph}\n\n![](images/chart.png)\n"
        markdown += "".join(f"\n## {title}\n\n{body}\n" for title, body in sections)
        archive.writestr("fixture.md", markdown)
        archive.writestr("fixture_middle.json", '{"pdf_info":[]}')
        archive.writestr("fixture_content_list_v2.json", "[]")
        archive.writestr("images/chart.png", image)
    result_zip = buffer.getvalue()


@app.get("/health")
async def health():
    return {"service": "cdp-v3-controlled-provider"}


@app.get("/v1/models")
async def models():
    return {"data": [{"id": "qwen3.5-4b"}]}


@app.get("/model-calls")
async def calls():
    return model_calls


@app.get("/document.pdf")
async def test_pdf():
    return Response(pdf, media_type="application/pdf")


@app.post("/tasks", status_code=202)
async def submit(request: Request):
    async with request.form() as form:
        if await form["files"].read() != pdf:
            return Response(status_code=400)
    task = str(uuid4())
    tasks.add(task)
    return {"task_id": task, "status": "pending"}


@app.get("/tasks/{task_id}")
async def status(task_id: str):
    return {"status": "completed"} if task_id in tasks else Response(status_code=404)


@app.get("/tasks/{task_id}/result")
async def result(task_id: str):
    return Response(result_zip, media_type="application/zip", status_code=200 if task_id in tasks else 404)


@app.post("/v1/chat/completions")
async def caption(request: Request):
    body = await request.json()
    assert body["model"] == "qwen3.5-4b"
    message = body["messages"][-1]["content"]
    if isinstance(message, str) and message.startswith("Reply with the single word OK"):
        model_calls["chat"]["verify"] += 1
        return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
    content = "A blue bar representing the calibration signal."
    verifying = isinstance(message, list) and message[0]["text"].startswith("Which color fills")
    model_calls["vlm_caption"]["verify" if verifying else "business"] += 1
    if verifying:
        pixels = pymupdf.Pixmap(b64decode(message[1]["image_url"]["url"].split(",", 1)[1]))
        content = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green",
                   (255, 255, 0): "yellow"}[pixels.pixel(0, 0)]
    return {"choices": [{"message": {"content": content},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 9}}


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    global embedding_calls
    body = await request.json()
    assert body["model"] in {"qwen3-embedding-0.6b", "Qwen/Qwen3-Embedding-0.6B", "s6-custom-local-embedding"}
    verifying = body["input"] == ["Cardiac rhythm", "Optical lens"]
    model_calls["embedding"]["verify" if verifying else "business"] += 1
    if not verifying:
        embedding_calls += 1
        if embedding_calls == 1 and body["model"] == "qwen3-embedding-0.6b":
            return Response(status_code=400)
    return {"data": [{"index": i, "embedding": [1.0, float("250" in value)] + [0.0] * 1022}
                     for i, value in enumerate(body["input"])]}


@app.post("/v1/rerank")
async def rerank(request: Request):
    body = await request.json()
    assert body["model"] in {
        "qwen3-reranker-0.6b",
        "Qwen/Qwen3-Reranker-0.6B",
        "fixture-cloud-alternate-reranker",
        "s6-custom-local-reranker",
    }
    verifying = body["query"] == "electrocardiogram"
    model_calls["reranker"]["verify" if verifying else "business"] += 1
    return {"results": [{"index": i, "relevance_score": 1.0 / (i + 1)}
                        for i in range(len(body["documents"]))], "usage": {"total_tokens": 17}}
