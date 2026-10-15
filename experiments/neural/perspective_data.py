"""perspective_data.py — teach JimsAI to answer about the person as "you", from data.

The shipped reader answers "How old am i" with "I am 23 years old." It echoes the memory's own voice
because its training answers about people are bare phrases ("Business Administration"). A person
answering someone about themselves says "You are 23." So the training answers about the user are
rewritten as natural second-person replies by a larger open model (Qwen2.5-3B-Instruct, Apache-2.0):
  input   the user's question + the gold answer (LongMemEval TRAIN half, LoCoMo conversations 0-1)
  output  one short reply addressed to the user
  kept    only if the reply still contains the gold answer word for word (anything else is dropped,
          so the teacher cannot change the fact)
Saves data/perspective_targets.json: {question + "\\t" + gold answer: reply}; llm_ground_train.py
--sentences uses it as the target for those questions.
Run (Kaggle GPU, internet on): perspective_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from conv_pointer import LOCOMO_URL, fetch
from lme import load

HERE = Path(__file__).parent
OUT = HERE / "data" / "perspective_targets.json"
TEACHER = "Qwen/Qwen2.5-3B-Instruct"
ASK = ("A person asked their personal assistant a question about their own life. The assistant knows the answer. "
       "Write the assistant's reply to that person in one short, natural sentence, speaking to them as 'you'. "
       "Use the answer exactly as given.\n\nQuestion: {q}\nAnswer: {a}\nReply:")


def pairs() -> list[tuple[str, str]]:
    out = [(q["question"], q["answers"][0]) for q in load("s") if q["split"] == "train" and not q["abstention"]]
    for ci, conv in enumerate(json.loads(fetch(LOCOMO_URL, HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))):
        if ci >= 2:
            break
        out += [(q["question"], str(q["answer"])) for q in conv["qa"] if q.get("category") in (1, 2, 4)]
    return list(dict.fromkeys(out))


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEACHER)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=torch.float16).to("cuda").eval()
    todo = pairs()
    print(f"{len(todo):,} question/answer pairs", flush=True)
    kept, out = 0, {}
    for i in range(0, len(todo), 32):
        batch = todo[i:i + 32]
        prompts = [tok.apply_chat_template([{"role": "user", "content": ASK.format(q=q, a=a)}], tokenize=False,
                                           add_generation_prompt=True) for q, a in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        for (q, a), x in zip(batch, g):
            reply = tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip()
            if a.lower() in reply.lower():                           # the fact must survive untouched
                out[f"{q}\t{a}"] = reply
                kept += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    sample = list(out.items())[:10]
    print(f"kept {kept:,} of {len(todo):,} rewrites (the rest changed the answer and were dropped)", flush=True)
    for k, v in sample:
        print("  ", k.split("\t")[0], "->", v, flush=True)
    import shutil
    shutil.copy(OUT, "/kaggle/working/perspective_targets.json") if Path("/kaggle/working").exists() else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
