import os, json, psutil
from tqdm import tqdm
from llama_index import ServiceContext, VectorStoreIndex, StorageContext, set_global_service_context
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.text_splitter import SentenceSplitter
from llama_index.schema import Document, MetadataMode
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

STAGING = True
CORPUS = "data/sample-corpus.json" if STAGING else "data/corpus.json"
QUERIES = "data/sample-rag.json"   if STAGING else "data/rag.json"
OUTPATH = "output/rankerC.json"
TOP_K = 10
EMBED_MODEL = "BAAI/bge-base-en-v1.5"

def load_docs(path):
    with open(path, "r") as f:
        items = json.load(f)
    return [Document(text=d["body"], metadata={
            "title": d["title"], "published_at": d["published_at"], "source": d["source"]
        }) for d in items]

def main():
    os.makedirs("output", exist_ok=True)
    if os.path.exists(OUTPATH): os.remove(OUTPATH)

    docs = load_docs(CORPUS)
    print(f"[C] loaded {len(docs)} docs")

    embed = HuggingFaceEmbedding(model_name=EMBED_MODEL, trust_remote_code=True)
    # probe dim
    dim = len(embed.get_text_embedding("probe"))
    faiss_index = faiss.IndexFlatIP(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage = StorageContext.from_defaults(vector_store=vector_store)

    service = ServiceContext.from_defaults(embed_model=embed, text_splitter=SentenceSplitter(chunk_size=256), llm=None)
    set_global_service_context(service)

    index = VectorStoreIndex.from_documents(docs, service_context=service, storage_context=storage)
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    print("[C] FAISS index ready")

    with open(QUERIES, "r") as f: queries = json.load(f)

    out = []
    for q in tqdm(queries):
        hits = retriever.retrieve(q["query"])
        out.append({
            "query": q["query"],
            "answer": q["answer"],
            "question_type": q["question_type"],
            "retrieval_list": [{"text": h.get_content(metadata_mode=MetadataMode.LLM), "score": h.get_score()} for h in hits],
            "gold_list": q["evidence_list"]
        })

    with open(OUTPATH, "w") as f: json.dump(out, f, indent=2)
    print(f"[C] wrote {OUTPATH}")
    print(f"[C] mem ≈ {psutil.Process(os.getpid()).memory_info().rss/1024**3:.2f} GB")

if __name__ == "__main__":
    main()
