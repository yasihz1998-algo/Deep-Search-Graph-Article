
import datetime as dt
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import feedparser

app = FastAPI(
    title="Science Deep Search",
    version="1.0.0",
    description="Unified scholarly search across arXiv and OpenAlex (no API keys required)."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def now_utc_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

TOPIC_ALIASES = {
    "gnn": ['"graph neural network"', "GNN", "GraphSAGE", "GAT", '"message passing"'],
    "knowledge-graph": ['"knowledge graph"', "KG", '"link prediction"', '"knowledge graph embedding"'],
    "viral-marketing": ['"viral marketing"', '"influence maximization"'],
    "information-propagation": ['"information diffusion"', '"information propagation"', "cascade", '"rumor propagation"'],
    "causality": ["causal", "causality", "counterfactual", "SCM"],
    "reasoning": ["reasoning", '"neuro-symbolic"', '"logical rules"'],
    "rumor": ["rumor", "misinformation", "disinformation"],
    "dynamic-graph": ['"dynamic graph"', '"temporal graph"', '"time-evolving network"'],
    "random-graph": ['"random graph"', '"Erdos-Renyi"', '"stochastic block model"'],
    "financial-modeling": ['"limit order book"', '"market microstructure"', "volatility", '"regime switching"', '"systemic risk"'],
    "time-series": ['"time series"', "forecasting"]
}

DEFAULT_CATEGORIES = ["cs.LG", "cs.AI", "cs.SI", "cs.IR", "cs.DB", "stat.ML", "math.PR", "physics.soc-ph", "q-fin.ST", "q-fin.TR", "q-fin.GN"]

def build_query(q: Optional[str], topics_csv: Optional[str]) -> str:
    terms: List[str] = []
    if q:
        terms.append(f"({q})")
    if topics_csv:
        for t in topics_csv.split(","):
            t = t.strip()
            if not t:
                continue
            aliases = TOPIC_ALIASES.get(t.lower())
            if aliases:
                terms.append("(" + " OR ".join(aliases) + ")")
    if not terms:
        terms = ['("graph neural network" OR "knowledge graph" OR "information diffusion" OR "causal")']
    return " AND ".join(terms)

async def fetch_arxiv(client: httpx.AsyncClient, query: str, recency_days: int, max_results: int, next_token: Optional[str]) -> Dict[str, Any]:
    start = int(next_token) if (next_token and next_token.isdigit()) else 0
    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": query + " AND (" + " OR ".join([f"cat:{c}" for c in DEFAULT_CATEGORIES]) + ")",
        "start": start,
        "max_results": min(max_results, 100),
        "sortBy": "lastUpdatedDate",
        "sortOrder": "descending"
    }
    r = await client.get(url, params=params, timeout=30)
    r.raise_for_status()
    feed = feedparser.parse(r.text)
    items = []
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=recency_days)
    for e in feed.entries:
        published = e.get("published")
        updated = e.get("updated") or published
        try:
            published_at = dt.datetime.fromisoformat(published.replace("Z","").replace("+00:00","")).isoformat() + "Z" if published else None
        except Exception:
            published_at = None
        try:
            updated_dt = dt.datetime.fromisoformat(updated.replace("Z","").replace("+00:00","")) if updated else None
        except Exception:
            updated_dt = None
        if updated_dt and updated_dt < cutoff:
            continue
        pdf_url = None
        for l in e.get("links", []):
            if l.get("type") == "application/pdf":
                pdf_url = l.get("href")
        categories = [t.get("term") for t in e.get("tags", []) if t.get("term")]
        authors = [a.get("name") for a in e.get("authors", []) if a.get("name")]
        items.append({
            "id": e.get("id") or e.get("arxiv_url") or e.get("link"),
            "title": e.get("title", "").strip().replace("\n"," "),
            "abstract": e.get("summary", "").strip().replace("\n"," "),
            "authors": authors,
            "year": int((published_at or "")[:4]) if published_at else None,
            "published_at": published_at or now_utc_iso(),
            "updated_at": updated_dt.isoformat() + "Z" if updated_dt else None,
            "source": "arxiv",
            "venue": None,
            "doi": None,
            "url": e.get("link"),
            "pdf_url": pdf_url,
            "primary_categories": categories,
            "keywords": [],
            "citations_count": None,
            "related_codes": []
        })
    new_next = str(start + len(items)) if len(items) == params["max_results"] else None
    return {"items": items, "next_token": new_next}

async def fetch_openalex(client: httpx.AsyncClient, query: str, recency_days: int, max_results: int, next_token: Optional[str]) -> Dict[str, Any]:
    per_page = min(max_results, 25)
    params = {
        "search": query,
        "from_publication_date": (dt.date.today() - dt.timedelta(days=recency_days)).isoformat(),
        "sort": "publication_date:desc",
        "per_page": per_page
    }
    if next_token:
        params["cursor"] = next_token
    url = "https://api.openalex.org/works"
    r = await client.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    items = []
    for w in data.get("results", []):
        pub_date = w.get("publication_date") or (w.get("from_created_date") or "")
        authors = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
        pdf_url = None
        oa = w.get("open_access") or {}
        if oa.get("oa_url"):
            pdf_url = oa.get("oa_url")
        items.append({
            "id": w.get("id"),
            "title": w.get("title"),
            "abstract": (w.get("abstract") or (w.get("abstract_inverted_index") and " ".join(sorted(w["abstract_inverted_index"].keys())))) or "",
            "authors": authors,
            "year": int(w["publication_year"]) if w.get("publication_year") else None,
            "published_at": (pub_date + "T00:00:00Z") if pub_date else now_utc_iso(),
            "updated_at": None,
            "source": "openalex",
            "venue": (w.get("host_venue") or {}).get("display_name"),
            "doi": w.get("doi"),
            "url": w.get("primary_location", {}).get("source", {}).get("url") or w.get("ids", {}).get("openalex"),
            "pdf_url": pdf_url,
            "primary_categories": [c["display_name"] for c in w.get("concepts", [])[:6]],
            "keywords": [c["display_name"] for c in w.get("concepts", [])[:12]],
            "citations_count": w.get("cited_by_count"),
            "related_codes": []
        })
    next_cursor = data.get("meta", {}).get("next_cursor")
    return {"items": items, "next_token": next_cursor}

def merge_results(results: List[Dict[str, Any]], max_results: int, sort: str) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for r in results:
        items.extend(r["items"])
    if sort == "date":
        items.sort(key=lambda x: (x.get("published_at") or ""), reverse=True)
    elif sort == "citations":
        items.sort(key=lambda x: (x.get("citations_count") or -1), reverse=True)
    items = items[:max_results]
    combined_next = None
    for r in results:
        if r.get("next_token"):
            combined_next = "1"
            break
    return {"items": items, "next_token": combined_next, "count": len(items)}

from fastapi.responses import JSONResponse

@app.get("/search")
async def search_papers(
    q: Optional[str] = Query(None, description="Free-text query"),
    topics: Optional[str] = Query(None, description="CSV of topic aliases to expand query"),
    sources: Optional[str] = Query("arxiv,openalex"),
    recency_days: int = Query(60, ge=1, le=3650),
    sort: str = Query("date", pattern="^(date|relevance|citations)$"),
    max_results: int = Query(25, ge=1, le=100),
    next_token: Optional[str] = Query(None)
):
    built = build_query(q, topics)
    srcs = [s.strip().lower() for s in (sources or "").split(",") if s.strip()]
    out = []
    async with httpx.AsyncClient(headers={"User-Agent": "science-deepsearch/1.0"}) as client:
        if "arxiv" in srcs:
            out.append(await fetch_arxiv(client, built.replace(" ", "+"), recency_days, max_results, next_token))
        if "openalex" in srcs:
            out.append(await fetch_openalex(client, built, recency_days, max_results, next_token))
    merged = merge_results(out, max_results, sort)
    return JSONResponse(content=merged)

@app.get("/papers/{pid}")
async def get_paper(pid: str):
    if pid.lower().startswith("https://api.openalex.org/"):
        async with httpx.AsyncClient() as client:
            r = await client.get(pid, timeout=30)
            if r.status_code == 404:
                raise HTTPException(404, "Not found")
            r.raise_for_status()
            w = r.json()
            pub_date = w.get("publication_date")
            authors = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
            pdf_url = None
            oa = w.get("open_access") or {}
            if oa.get("oa_url"):
                pdf_url = oa.get("oa_url")
            return {
                "id": w.get("id"),
                "title": w.get("title"),
                "abstract": (w.get("abstract") or (w.get("abstract_inverted_index") and " ".join(sorted(w["abstract_inverted_index"].keys())))) or "",
                "authors": authors,
                "year": int(w["publication_year"]) if w.get("publication_year") else None,
                "published_at": (pub_date + "T00:00:00Z") if pub_date else now_utc_iso(),
                "updated_at": None,
                "source": "openalex",
                "venue": (w.get("host_venue") or {}).get("display_name"),
                "doi": w.get("doi"),
                "url": w.get("primary_location", {}).get("source", {}).get("url") or w.get("ids", {}).get("openalex"),
                "pdf_url": pdf_url,
                "primary_categories": [c["display_name"] for c in w.get("concepts", [])[:6]],
                "keywords": [c["display_name"] for c in w.get("concepts", [])[:12]],
                "citations_count": w.get("cited_by_count"),
                "related_codes": []
            }
    async with httpx.AsyncClient(headers={"User-Agent": "science-deepsearch/1.0"}) as client:
        url = "http://export.arxiv.org/api/query"
        params = {"search_query": f'id:{pid}', "max_results": 1}
        r = await client.get(url, params=params, timeout=30)
        r.raise_for_status()
        feed = feedparser.parse(r.text)
        if not feed.entries:
            raise HTTPException(404, "Not found")
        e = feed.entries[0]
        published = e.get("published")
        updated = e.get("updated") or published
        try:
            published_at = dt.datetime.fromisoformat(published.replace("Z","").replace("+00:00","")).isoformat() + "Z" if published else None
        except Exception:
            published_at = None
        authors = [a.get("name") for a in e.get("authors", []) if a.get("name")]
        pdf_url = None
        for l in e.get("links", []):
            if l.get("type") == "application/pdf":
                pdf_url = l.get("href")
        categories = [t.get("term") for t in e.get("tags", []) if t.get("term")]
        return {
            "id": e.get("id") or pid,
            "title": e.get("title", "").strip().replace("\\n"," "),
            "abstract": e.get("summary", "").strip().replace("\\n"," "),
            "authors": authors,
            "year": int((published_at or "")[:4]) if published_at else None,
            "published_at": published_at or now_utc_iso(),
            "updated_at": updated,
            "source": "arxiv",
            "venue": None,
            "doi": None,
            "url": e.get("link"),
            "pdf_url": pdf_url,
            "primary_categories": categories,
            "keywords": [],
            "citations_count": None,
            "related_codes": []
        }

@app.get("/collections")
def collections():
    return [
        {
            "id": "gnn-latest",
            "label": "Latest in GNNs",
            "query": "graph neural network OR GNN OR message passing neural network OR GraphSAGE OR GAT",
            "topics": ["gnn", "dynamic-graph"],
            "sources": ["arxiv", "openalex"],
            "created_at": now_utc_iso()
        },
        {
            "id": "kg-reasoning",
            "label": "Knowledge Graph + Reasoning",
            "query": "knowledge graph OR KG AND (reasoning OR logical rules OR neuro-symbolic)",
            "topics": ["knowledge-graph", "reasoning"],
            "sources": ["arxiv", "openalex"],
            "created_at": now_utc_iso()
        },
        {
            "id": "viral-propagation",
            "label": "Viral/Information Propagation & Rumor",
            "query": "(information diffusion OR information propagation OR rumor) AND (graph OR social network)",
            "topics": ["viral-marketing", "information-propagation", "rumor"],
            "sources": ["arxiv", "openalex"],
            "created_at": now_utc_iso()
        },
        {
            "id": "causality-dyn-graphs",
            "label": "Causality on Dynamic Graphs",
            "query": "(causal OR causality OR SCM OR counterfactual) AND (dynamic graph OR temporal network)",
            "topics": ["causality", "dynamic-graph"],
            "sources": ["arxiv", "openalex"],
            "created_at": now_utc_iso()
        },
        {
            "id": "finance-modeling-iran-ready",
            "label": "Financial Market Modeling (Iran-ready)",
            "query": "(market microstructure OR order flow OR limit order book OR volatility forecasting OR regime switching OR systemic risk) AND (emerging market OR frontier market OR Tehran OR TSE OR TSETMC OR KODAL OR Iran)",
            "topics": ["financial-modeling", "time-series"],
            "sources": ["arxiv", "openalex"],
            "created_at": now_utc_iso()
        }
    ]
