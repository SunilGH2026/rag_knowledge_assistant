from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from rag_core import init_db, ingest, answer

app = FastAPI(title="Local RAG Knowledge Assistant")

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/init")
def initialize():
    try:
        init_db()
        return {"status": "initialized"}
    except Exception as exc:
        raise HTTPException(503, str(exc))

@app.post("/ingest")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if not name.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(400, "Only PDF, TXT, MD supported")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        content = await file.read(10 * 1024 * 1024 + 1)
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(413, "File exceeds 10 MB")
        path.write_bytes(content)
        try:
            return ingest(path, name)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(503, str(exc))

@app.post("/ask")
def ask(query: Question):
    try:
        return answer(query.question, query.top_k)
    except Exception as exc:
        raise HTTPException(503, str(exc))
