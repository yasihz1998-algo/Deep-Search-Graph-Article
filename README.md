
# Science Deep Search (GitHub-Ready)

Minimal FastAPI backend for unified scholarly search on **arXiv** and **OpenAlex** (no API keys).  
Connect it to **GPT Actions** by importing `openapi.json` URL.

## Local run
```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
- Docs: http://localhost:8000/docs
- OpenAPI JSON: http://localhost:8000/openapi.json

## Deploy on Render
1) Push this folder to a GitHub repo.
2) On Render → **New → Web Service** → pick the repo.
3) Build Command:
```
pip install -r requirements.txt
```
4) Start Command:
```
uvicorn app:app --host 0.0.0.0 --port 10000
```
5) Or use Blueprint: `render.yaml` is included (Render → Blueprints → use repo URL).

## Add as a GPT Action
- ChatGPT → Create a GPT → **Actions** → **Add Action** → **Import from URL**
- Enter `https://<your-deployed-host>/openapi.json` (or ngrok URL)
- Authentication: None
- Save → Test

## Example calls
- `GET /collections`
- `GET /search?q=graph neural network&topics=gnn,dynamic-graph&recency_days=60&max_results=10`
- `GET /search?topics=knowledge-graph,reasoning&sort=date`
- `GET /papers/{openalex_id or arxiv_id}`

## Notes
- For **Iran-ready finance modeling**, use the `finance-modeling-iran-ready` collection.
- To add **Semantic Scholar** later, add a new fetch function with your API key and normalize into the same output schema.
