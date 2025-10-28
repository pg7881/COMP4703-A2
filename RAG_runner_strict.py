import argparse, json, os, re, sys
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM_PROMPT = """You are a precise QA assistant.
Return ONLY the shortest exact answer string.
No explanations. No extra words. No punctuation unless part of the answer.
If the answer is a name or phrase, output that name/phrase only.
"""

def load_retrieval(path):
    with open(path, "r") as f:
        data = json.load(f)
    return data

def clean_answer(text: str) -> str:
    text = text.splitlines()[0]
    text = re.sub(r"^\s*(answer|output|prediction)\s*[:\-]\s*", "", text, flags=re.I)
    text = text.strip().strip('"').strip("'").strip()
    return text

def truncate_to_tokens(text, tok, max_tokens):
    ids = tok(text, truncation=True, max_length=max_tokens, add_special_tokens=False)["input_ids"]
    return tok.decode(ids, skip_special_tokens=True)

def build_prompt(query, contexts, limit_chars=800):
    ctx_text = "\n\n".join(
        f"[CONTEXT {i+1}]\n{c[:limit_chars]}" for i, c in enumerate(contexts)
    )
    return f"""[TASK]
Answer the question using the contexts. Return ONLY the shortest exact answer string.

[QUESTION]
{query}

[CONTEXTS]
{ctx_text}

[FORMAT]
Output just the answer text. No extra words.
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max_ctx", type=int, default=1800)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--hf_home", default="./hf_cache")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", args.hf_home)
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(args.hf_home, "hub"))

    data = load_retrieval(args.retrieval)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    out = []
    for item in tqdm(data):
        query = item["query"]
        gold = item["answer"]
        qtype = item.get("question_type", "inference_query")
        retrieval_list = item.get("retrieval_list", [])

        contexts = [r.get("text", "") for r in retrieval_list[:args.topk] if r.get("text")]

        prompt = build_prompt(query, contexts)
        system = f"<|system|>\n{SYSTEM_PROMPT}\n"
        user = f"<|user|>\n{prompt}\n"
        assistant = "<|assistant|>\n"
        full_prompt = system + user + assistant
        full_prompt = truncate_to_tokens(full_prompt, tok, args.max_ctx)

        inputs = tok(full_prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_text = tok.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = clean_answer(gen_text)

        out.append({
            "query": query,
            "answer": gold,
            "question_type": qtype,
            "model_answer": pred,   # ✅ fixed key for evaluator
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[OK] Wrote {args.out}")

if __name__ == "__main__":
    main()
