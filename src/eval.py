import argparse
import random
import time

import torch

from common import ALLOWED, FIELDS, load_jsonl, load_model, log_run, messages, parse, save_jsonl, score

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="demo")
parser.add_argument("--split", default="data/val.jsonl")
parser.add_argument("--adapter")
parser.add_argument("--qlora", action="store_true")
parser.add_argument("--fewshot", action="store_true")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--text")
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)

rows = load_jsonl(args.split)
shots = []
if args.fewshot:
    train = load_jsonl("data/train.jsonl")
    rng = random.Random(args.seed)
    for lang in ALLOWED["language"]:
        pool = [r for r in train if r["language"] == lang and not r["synthetic"]]
        pool = pool or [r for r in train if r["language"] == lang]
        shots.append(rng.choice(pool))

tokenizer, model = load_model(args.qlora, args.adapter)
model.eval()
torch.cuda.reset_peak_memory_stats()


def generate(text):
    prompt = tokenizer.apply_chat_template(messages(text, shots), tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


if args.text:
    print(generate(args.text))
    raise SystemExit

preds = []
for row in rows:
    start = time.perf_counter()
    output = generate(row["text"])
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    pred, reply = parse(output)
    preds.append({
        "id": row["id"],
        "language": row["language"],
        "gold": {k: row[k] for k in FIELDS},
        "pred": pred,
        "reply": reply,
        "output": output,
        "scores": score(pred, row),
        "latency": latency,
    })

save_jsonl(preds, f"results/preds/{args.name}.jsonl")

n = len(preds)
field_acc = sum(sum(p["scores"].values()) / 4 for p in preds) / n
valid_json = sum(p["pred"] is not None for p in preds) / n
latency = sum(p["latency"] for p in preds) / n
peak = torch.cuda.max_memory_allocated() / 1e9

print("field accuracy", round(field_acc, 4), "valid json", round(valid_json, 4), "latency", round(latency, 3), "peak GB", round(peak, 2))
for k in FIELDS:
    print(" ", k, round(sum(p["scores"][k] for p in preds) / n, 4))
for lang in ALLOWED["language"]:
    part = [p for p in preds if p["language"] == lang]
    if part:
        print(" ", lang, len(part), round(sum(sum(p["scores"].values()) / 4 for p in part) / len(part), 4))

setup = "fewshot" if args.fewshot else ("qlora" if args.qlora else "lora")
log_run({
    "kind": "eval",
    "name": args.name,
    "split": args.split,
    "setup": setup,
    "seed": args.seed,
    "field_acc": round(field_acc, 4),
    "valid_json": round(valid_json, 4),
    "peak_mem_gb": round(peak, 2),
    "latency_s": round(latency, 3),
})
