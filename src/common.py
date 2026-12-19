import csv
import json
import os
from datetime import datetime

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FIELDS = ["product", "problem_type", "customer_request", "language"]
ALLOWED = {
    "product": ["electronics", "appliances", "clothing", "shoes", "cosmetics", "food", "furniture", "kids", "home", "other"],
    "problem_type": ["damaged", "wrong_item", "late"],
    "customer_request": ["refund", "replacement", "repair", "delivery", "compensation", "none"],
    "language": ["kk", "ru", "mixed"],
}

SYSTEM = f"""You read a customer complaint about goods. It is written in Kazakh, Russian or a mix of both.
First write one line of JSON with exactly these keys and one allowed value for each:
"product": {", ".join(ALLOWED["product"])}
"problem_type": {", ".join(ALLOWED["problem_type"])} (damaged = broken, defective or spoiled; wrong_item = wrong model, size, color or missing parts; late = delayed or not delivered)
"customer_request": {", ".join(ALLOWED["customer_request"])} (none = no clear request)
"language": {", ".join(ALLOWED["language"])}
Then on a new line write a short polite reply to the customer in the language of the complaint."""

RUN_FIELDS = ["time", "kind", "name", "split", "setup", "rank", "seed", "field_acc", "valid_json",
              "peak_mem_gb", "latency_s", "train_time_s", "trainable_params", "final_loss", "note"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def target(row):
    labels = {k: row[k] for k in FIELDS}
    return json.dumps(labels, ensure_ascii=False) + "\n" + row["reply"]


def messages(text, shots=()):
    result = [{"role": "system", "content": SYSTEM}]
    for shot in shots:
        result.append({"role": "user", "content": shot["text"]})
        result.append({"role": "assistant", "content": target(shot)})
    result.append({"role": "user", "content": text})
    return result


def parse(output):
    start = output.find("{")
    if start == -1:
        return None, output.strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(output[start:])
    except json.JSONDecodeError:
        return None, output.strip()
    reply = output[start + end:].strip()
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return None, reply
    return obj, reply


def normalize(value):
    return str(value).strip().lower()


def score(pred, gold):
    if pred is None:
        return {k: 0 for k in FIELDS}
    return {k: int(normalize(pred[k]) == gold[k]) for k in FIELDS}


def load_model(qlora=False, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    quant = None
    if qlora:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, quantization_config=quant, device_map="cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        if not qlora:
            model = model.merge_and_unload()
    return tokenizer, model


def log_run(row, path="results/runs.csv"):
    row = {"time": datetime.now().isoformat(timespec="seconds"), **row}
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS, restval="")
        if new:
            writer.writeheader()
        writer.writerow(row)
