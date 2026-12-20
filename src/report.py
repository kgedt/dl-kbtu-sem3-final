import json

import numpy as np
import polars as pl
from xlsxwriter import Workbook

SETUPS = {"fewshot": "fewshot", "lora": "lora_r32", "qlora": "qlora_r32"}
FIELDS = ["product", "problem_type", "customer_request", "language"]

rows = []
for setup, prefix in SETUPS.items():
    for seed in range(3):
        name = f"{prefix}_s{seed}_test"
        for line in open(f"results/preds/{name}.jsonl", encoding="utf-8"):
            p = json.loads(line)
            row = {"setup": setup, "seed": seed, "name": name, "id": p["id"], "lang": p["language"], "valid": p["pred"] is not None}
            for k in FIELDS:
                row[k] = p["scores"][k]
                row[k + "_gold"] = p["gold"][k]
                row[k + "_pred"] = p["pred"][k] if p["pred"] else None
            rows.append(row)

preds = pl.DataFrame(rows).with_columns(acc=pl.mean_horizontal(FIELDS))
preds = preds.join(pl.read_ndjson("results/halluc.jsonl"), on=["name", "id"])
preds = preds.with_columns(good=~pl.col("hallucination") & (pl.col("quality") == 3))

runs = pl.read_csv("results/runs.csv")
evals = runs.filter(pl.col("kind") == "eval").select("name", "latency_s", "peak_mem_gb")
trains = runs.filter(pl.col("kind") == "train").select(
    (pl.col("name") + "_test").alias("name"),
    (pl.col("train_time_s") / 60).alias("train_min"),
    pl.col("peak_mem_gb").alias("train_peak_gb"),
    "trainable_params",
)

per_run = (
    preds.group_by("setup", "seed", "name")
    .agg(pl.col("acc", "valid", "hallucination", "quality", "good").mean())
    .join(evals, on="name")
    .join(trains, on="name", how="left")
)

main = per_run.group_by("setup").agg(
    pl.col("acc").mean().alias("field_acc"),
    pl.col("acc").std().alias("field_acc_std"),
    pl.col("valid").mean().alias("valid_json"),
    pl.col("hallucination").mean(),
    pl.col("hallucination").std().alias("hallucination_std"),
    pl.col("quality").mean(),
    pl.col("good").mean().alias("good_replies"),
    pl.col("peak_mem_gb").max().alias("eval_peak_gb"),
    pl.col("latency_s").mean(),
    pl.col("train_min").mean(),
    pl.col("train_peak_gb").max(),
    pl.col("trainable_params").first(),
)

per_complaint = preds.group_by("setup", "id").agg(pl.col("acc").mean()).pivot(on="setup", index="id", values="acc")


def bootstrap(a, b):
    diff = (per_complaint[a] - per_complaint[b]).to_numpy()
    rng = np.random.default_rng(0)
    means = [rng.choice(diff, len(diff)).mean() for _ in range(10_000)]
    return {"comparison": f"{a} - {b}", "diff": diff.mean(), "ci_low": np.percentile(means, 2.5), "ci_high": np.percentile(means, 97.5)}


boot = pl.DataFrame([bootstrap("lora", "fewshot"), bootstrap("qlora", "fewshot"), bootstrap("lora", "qlora")])

by_language = preds.group_by("setup", "lang").agg(
    (pl.len() / 3).alias("n"),
    pl.col("acc", *FIELDS).mean(),
    pl.col("hallucination", "quality").mean(),
)

errors = pl.concat([
    preds.filter(pl.col("valid") & (pl.col(k) == 0))
    .group_by("setup", "lang", pl.col(k + "_gold").alias("gold"), pl.col(k + "_pred").alias("pred"))
    .agg(count=pl.len())
    .with_columns(field=pl.lit(k))
    for k in FIELDS
])

h, q = pl.col("hallucination"), pl.col("quality")
matrix = preds.group_by("setup").agg(
    (~h & (q == 1)).mean().alias("no_halluc_q1"),
    (~h & (q == 2)).mean().alias("no_halluc_q2"),
    (~h & (q == 3)).mean().alias("no_halluc_q3"),
    (h & (q == 1)).mean().alias("halluc_q1"),
    (h & (q == 2)).mean().alias("halluc_q2"),
    (h & (q == 3)).mean().alias("halluc_q3"),
)

pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=3)
print(main.sort("setup"))
print(boot)

with Workbook("results/report.xlsx") as wb:
    main.sort("setup").write_excel(wb, worksheet="main", float_precision=3)
    boot.write_excel(wb, worksheet="bootstrap", float_precision=3)
    per_run.sort("setup", "seed").write_excel(wb, worksheet="per_run", float_precision=3)
    by_language.sort("setup", "lang").write_excel(wb, worksheet="by_language", float_precision=3)
    errors.sort("setup", "lang", "field", "count", descending=[False, False, False, True]).write_excel(wb, worksheet="errors")
    matrix.sort("setup").write_excel(wb, worksheet="halluc_x_quality", float_precision=3)
