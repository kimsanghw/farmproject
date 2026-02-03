import os
from typing import List, Dict, Any
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "farm_knowledge")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

_client = None
_collection = None

def get_collection():
    global _client, _collection
    if _collection is not None:
        return _collection

    _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    ef = None
    if OPENAI_API_KEY:
        ef = OpenAIEmbeddingFunction(api_key=OPENAI_API_KEY, model_name="text-embedding-3-small")

    _collection = _client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection

def retrieve(query: str, top_n: int = 5) -> List[Dict[str, Any]]:
    col = get_collection()
    res = col.query(
        query_texts=[query],
        n_results=top_n,
        include=["documents", "metadatas", "distances", "ids"],
    )

    docs = []
    ids = res.get("ids", [[]])[0]
    metadatas = res.get("metadatas", [[]])[0]
    distances = res.get("distances", [[]])[0]
    documents = res.get("documents", [[]])[0]

    for doc_id, md, dist, doc in zip(ids, metadatas, distances, documents):
        # cosine distance -> score로 바꾸고 싶으면 대충 (1 - dist) 같은 형태로
        score = float(1.0 - dist) if dist is not None else 0.0
        docs.append({
            "doc_id": str(doc_id),
            "title": (md or {}).get("title", ""),
            "source": (md or {}).get("source", ""),
            "score": score,
            "snippet": (doc[:500] + "…") if doc and len(doc) > 500 else (doc or ""),
        })
    return docs
