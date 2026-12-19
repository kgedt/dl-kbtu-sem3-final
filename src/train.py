import argparse
import random
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import get_linear_schedule_with_warmup

from common import load_jsonl, load_model, log_run, messages, target

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--rank", type=int, default=8)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--qlora", action="store_true")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--data", default="data/train.jsonl")
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)

tokenizer, model = load_model(args.qlora)

if args.qlora:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

config = LoraConfig(
    r=args.rank,
    lora_alpha=2*args.rank,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print("trainable params", trainable, "of", total)


def encode(row):
    prompt = tokenizer.apply_chat_template(messages(row["text"]), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt)["input_ids"]
    full_ids = tokenizer(prompt + target(row) + tokenizer.eos_token)["input_ids"][:512]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels[:len(full_ids)]


rows = load_jsonl(args.data)
data = [encode(row) for row in rows]
print("train examples", len(data))
steps = args.epochs * ((len(data) + args.batch - 1) // args.batch)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)

model.train()
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
step = 0

for epoch in range(args.epochs):
    random.shuffle(data)
    for i in range(0, len(data), args.batch):
        batch = data[i:i + args.batch]
        length = max(len(ids) for ids, _ in batch)
        input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * (length - len(ids)) for ids, _ in batch]).cuda()
        labels = torch.tensor([lab + [-100] * (length - len(lab)) for _, lab in batch]).cuda()
        mask = torch.tensor([[1] * len(ids) + [0] * (length - len(ids)) for ids, _ in batch]).cuda()
        loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        if step % 10 == 0:
            print("epoch", epoch, "step", step, "of", steps, "loss", round(loss.item(), 4))


train_time = time.perf_counter() - start
peak = torch.cuda.max_memory_allocated() / 1e9
model.save_pretrained(f"results/adapters/{args.name}")
print("train time", round(train_time, 1), "s, peak GB", round(peak, 2))

log_run({
    "kind": "train",
    "name": args.name,
    "setup": "qlora" if args.qlora else "lora",
    "rank": args.rank,
    "seed": args.seed,
    "peak_mem_gb": round(peak, 2),
    "train_time_s": round(train_time, 1),
    "trainable_params": trainable,
    "final_loss": round(loss.item(), 4),
    "note": args.data,
})
