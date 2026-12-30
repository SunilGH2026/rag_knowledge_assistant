# Local RAG Knowledge Assistant

A runnable learning project: PDF/TXT/MD -> chunks -> Sentence Transformers -> PostgreSQL/pgvector -> semantic retrieval -> Ollama -> answer + source references. The included `knowledge.txt` contains **fictional** HR policies.

## Requirements
- Windows 10/11, Python 3.11 recommended, Git optional
- Docker Desktop with WSL2/virtualization enabled, or a local PostgreSQL instance with pgvector installed
- Ollama installed and running
- Internet for initial package and model downloads

## Windows PowerShell setup

```powershell
cd rag_knowledge_assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env

docker compose up -d
ollama pull llama3.2:3b
python init_db.py
python ingest.py knowledge.txt
python ask.py "How many days of annual leave do employees receive?"
```

If PowerShell blocks activation, run `.venv\Scripts\python.exe` instead of `python` and `.venv\Scripts\pip.exe` instead of `pip`, or use Command Prompt with `.venv\Scripts\activate.bat`.

Ollama must be running locally before `ask.py`. On Windows, starting the Ollama application normally runs its local service. If Docker Desktop is unavailable, configure `DATABASE_URL` in `.env` to point to an existing PostgreSQL database with pgvector installed.

## API and UI (two separate terminals, with venv active)

```powershell
uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs to try `/health`, `/init`, `/ingest`, and `/ask`.

In another terminal:

```powershell
streamlit run ui.py
```

## Example API request

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' -Body '{"question":"What is the remote work policy?"}'
```

## Limitations
- Local learning demo only: **no authentication, authorization, tenant isolation, audit retention, or prompt-injection guarantee**. Do not expose API publicly or upload private company data.
- Text-based PDFs only; scanned PDFs need OCR.
- Re-ingesting the same filename replaces its chunks; filenames are the demo document identifier.
- Source references identify retrieved chunks, not verified factual support. Always verify answers against the source.
- English embedding model, 384 dimensions; changing model dimensions requires a database migration.
- Exact cosine nearest-neighbor search is used; add an HNSW index for larger corpora.
- Models may be large and first downloads require network access.
- This package does not include Kafka, Spark or Airflow. Add them after validating the basic RAG path.

## Technical references
- https://github.com/pgvector/pgvector
- https://github.com/pgvector/pgvector-python
- https://docs.ollama.com/api/generate
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
