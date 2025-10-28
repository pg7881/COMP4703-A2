# RAG_runner.py
import os
import json
import argparse
import re
from tqdm import tqdm

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
)

INSUF = "Insufficient Data"

SYSTEM_PROMPT = """You are a QA system. Use ONLY the provided context.
Rules:
- If the answer is present, respond EXACTLY: The answer to the question is "<answer>"
- If the context does not contain the answer, respond EXACTLY: Insufficient Data
- Do not add any other text, punctuation, or explanation."""

def load_retrieval(path):
    with open(path, "r") as f:
        return json.load(f)

def build_prompt(context_chunks, question):
    ctx = "\n\n".join(context_chunks)
    return f"""{SYSTEM_PROMPT}

Context:
{ctx}

Question:
{question}
"""

def normalize_answer_text(text: str) -> str:
    t = text.strip()

    m = re.search(r'The answer to the question is\s*"(.*?)"\s*$', t)
    if m:
        ans = m.group(1).strip()
        if ans:
            return f'The answer to the question is "{ans}"'

    if re.search(r'\binsufficient\s+data\b', t, flags=re.I):
        return INSUF

    m = re.search(r'"([^"]+)"', t)
    if m:
        ans = m.group(1).strip()
        if ans:
            return f'The answer to the question is "{ans}"'

    m = re.search(r'(?:answer\s*[:\-]\s*|final\s*answer\s*[:\-]\s*)(.+)', t, flags=re.I)
    if m:
        ans = m.group(1).strip().splitlines()[0]
        ans = ans.split(".")[0].strip()
        if ans:
            return f'The answer to the question is "{ans}"'

    ans = t.splitlines()[0].strip()
    ans = " ".join(ans.split()[:8]).strip().strip(".")
    if not ans:
        return INSUF
    return f'The answer to the question is "{ans}"'

@torch.no_grad()
def generate_text(tokenizer, model, prompt, max_new_tokens=128, temperature=0.0):
    is_encoder_decoder = getattr(model.config, "is_encoder_decoder", False)

    if is_encoder_decoder:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-6),
            num_beams=1 if temperature > 0 else 1,
        )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        return text
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-6),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text

def topk_context(retrieval_list, k=5):
    return [r["text"] for r in retrieval_list[:k] if "text" in r]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    data = load_retrieval(args.retrieval)

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if getattr(cfg, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )

    if device == "cpu":
        model = model.to("cpu")

    outputs = []
    for item in tqdm(data):
        question = item["query"]
        ctx_chunks = topk_context(item["retrieval_list"], k=args.topk)
        prompt = build_prompt(ctx_chunks, question)

        raw = generate_text(
            tok, model, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature
        )
        final_text = normalize_answer_text(raw)

        rec = {
            "query": item["query"],
            "question_type": item.get("question_type", ""),
            "model_answer": final_text,
            "answer": item.get("answer", ""),
        }
        outputs.append(rec)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    print(f"[OK] Wrote {args.out}")

if __name__ == "__main__":
    main()
