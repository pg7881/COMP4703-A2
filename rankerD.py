import os, json, psutil
from tqdm import tqdm
from llama_index import ServiceContext, VectorStoreIndex, KeywordTableIndex, set_global_service_context
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.text_splitter import SentenceSplitter
from llama_index.schema import Document, MetadataMode

STAGING = True
CORPUS = "data/sample-corpus.json" if STAGING else "data/corpus.json"
QUERIES = "data/sample-rag.json"   if STAGING else "data/rag.json"
OUTPATH = "output/rankerD.json"

K_DENSE = 50
K_KW    = 50
TOP_K   = 10
W_DENSE = 0.6
W_KW    = 0.4
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_docs(path):
    with open(path, "r") as f:
        items = json.load(f)
    return [Document(text=d["body"], metadata={
            "title": d["title"], "published_at": d["published_at"], "source": d["source"]
        }) for d in items]

def hybrid_retrieve(dense_ret, kw_ret, query, top_k=TOP_K, w_dense=W_DENSE, w_kw=W_KW):
    d_res = dense_ret.retrieve(query)
    k_res = kw_ret.retrieve(query)

    scores = {}
    def add(block, w):
        vals = [r.score for r in block if r.score is not None]
        if not vals: return
        mn, mx = min(vals), max(vals)
        rng = (mx - mn) or 1.0
        for r in block:
            if r.score is None: continue
            # node id compatibility across versions
            nid = getattr(r, "node_id", None) or getattr(getattr(r, "node", None), "node_id", None)
            if not nid: continue
            norm = (r.score - mn) / rng
            scores[nid] = scores.get(nid, 0.0) + w * norm

    add(d_res, w_dense)
    add(k_res, w_kw)

    top_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    keep = {nid for nid,_ in top_ids}

    pool = {}
    for r in d_res + k_res:
        nid = getattr(r, "node_id", None) or getattr(getattr(r, "node", None), "node_id", None)
        if nid and nid not in pool:
            pool[nid] = r
    fused = [pool[nid] for nid,_ in top_ids if nid in pool]
    return fused

def main():
    os.makedirs("output", exist_ok=True)
    if os.path.exists(OUTPATH): os.remove(OUTPATH)

    docs = load_docs(CORPUS)
    print(f"[D] loaded {len(docs)} docs")

    embed = HuggingFaceEmbedding(model_name=EMBED_MODEL, trust_remote_code=True)
    service = ServiceContext.from_defaults(embed_model=embed, text_splitter=SentenceSplitter(chunk_size=256), llm=None)
    set_global_service_context(service)

    dense_index = VectorStoreIndex.from_documents(docs, service_context=service)
    kw_index    = KeywordTableIndex.from_documents(docs)
    dense_ret = dense_index.as_retriever(similarity_top_k=K_DENSE)
    kw_ret    = kw_index.as_retriever(similarity_top_k=K_KW)
    print("[D] hybrid retrievers ready")

    with open(QUERIES, "r") as f: queries = json.load(f)

    out = []
    for q in tqdm(queries):
        hits = hybrid_retrieve(dense_ret, kw_ret, q["query"])
        out.append({
            "query": q["query"],
            "answer": q["answer"],
            "question_type": q["question_type"],
            "retrieval_list": [{"text": h.get_content(metadata_mode=MetadataMode.LLM), "score": h.get_score()} for h in hits],
            "gold_list": q["evidence_list"]
        })

    with open(OUTPATH, "w") as f: json.dump(out, f, indent=2)
    print(f"[D] wrote {OUTPATH}")
    print(f"[D] mem ≈ {psutil.Process(os.getpid()).memory_info().rss/1024**3:.2f} GB")

if __name__ == "__main__":
    main()
