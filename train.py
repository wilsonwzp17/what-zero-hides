"""Optional single-pair replication. Requires a local copy of the pinned model.

The original experiment ran with a separate orchestration and audit harness.
This is a portable adaptation of its training and scoring path.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from lookup import CITIES, DATA, NUMBERS, SEEDS, STEPS
from lookup import batches, evaluation, load_tables, read_csv, training, verify_orders
from reproduce import check_files, pct

MODEL = json.loads((DATA / "model.json").read_text())


def weight_digest(model):
    """Hash the names, shapes, dtypes and bytes in the same order as the archive."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
        h.update(memoryview(value.detach().cpu().contiguous().numpy()))
    return h.hexdigest()


def inputs(path):
    from tokenizers import Tokenizer

    if hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest() != MODEL["sha256"]["tokenizer.json"]:
        raise ValueError("Unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    labels = {i: " " + text for text, i in {**NUMBERS, **CITIES}.items()}

    def encode(q):
        ids = tokenizer.encode(q.prompt, add_special_tokens=False).ids
        whole = tokenizer.encode(q.prompt + labels[q.target], add_special_tokens=False).ids
        if len(ids) != 25 or ids.count(q.target) != 1 or whole != ids + [q.target]:
            raise ValueError(f"Wrong prompt boundary for {q.key}")
        return ids

    tables = load_tables()
    examples = {stage: training(tables, stage) for stage in ("first", "second")}
    encoded = {q.key: encode(q) for stage in examples.values() for q in stage.values()}
    verify_orders(tables, encoded)

    # Preserve the scoring batches: four city queries, then four number queries.
    pairs = evaluation(tables)
    panel = []
    for start in range(0, len(pairs), 4):
        for group in zip(*pairs[start:start + 4]):
            panel.extend((encode(q), q.target, q.candidates) for q in group)
    return examples, encoded, panel


def fit(model, examples, tokens, stage, seed, after_step):
    import torch
    from torch.nn.functional import cross_entropy

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, betas=(.9, .999),
                                  eps=1e-8, weight_decay=.01)
    for step, keys in enumerate(batches(examples, stage, seed), 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        x = torch.tensor([tokens[key] for key in keys])
        y = torch.tensor([examples[key].target for key in keys])
        # x stops at the final colon. Its last position predicts the answer token.
        scores = model(x, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        loss = cross_entropy(scores, y)
        if not math.isfinite(loss.item()):
            raise ValueError(f"Nonfinite loss at step {step}")
        loss.backward()
        if any(p.grad is None for p in model.parameters()):
            raise ValueError("A parameter is missing its gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        after_step(step)


def evaluate(model, panel):
    """Return four counts in the same order as the released checkpoint CSV."""
    import torch

    model.eval()
    old = numeric = four = new = 0
    numbers = torch.tensor(sorted(NUMBERS.values()))
    with torch.inference_mode():
        for offset in range(0, len(panel), 128):
            ids, gold, candidates = zip(*panel[offset:offset + 128])
            logits = model(torch.tensor(ids), logits_to_keep=1, use_cache=False).logits[:, -1, :]
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logit")
            # Each block of eight rows contains four old and four new prompts.
            first = torch.arange(len(ids)) % 8 < 4
            right = torch.tensor(gold)
            top = logits.argmax(dim=1)
            old += (top[first] == right[first]).sum().item()
            new += (top[~first] == right[~first]).sum().item()
            x = logits[first]
            restricted = numbers[x[:, numbers].argmax(dim=1)]
            numeric += (restricted == right[first]).sum().item()
            shown = torch.tensor(candidates)[first].sort(dim=1).values
            index = x.gather(1, shown).argmax(dim=1, keepdim=True)
            four += (shown.gather(1, index).squeeze(1) == right[first]).sum().item()
    return old, numeric, four, new


def run_pair(args, examples, tokens, panel):
    import torch
    from transformers import AutoModelForCausalLM

    for name, expected in MODEL["sha256"].items():
        with (args.model / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong version of {name}")
    torch.set_num_threads(10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["any_correct", "number_correct", "four_correct", "new_correct"]
    if args.verify:
        fingerprints = {(r["run"], int(r["update"])): r["weights_sha256"] for r in read_csv("states.csv")}
        with (DATA.parent / "results" / "checkpoints.csv").open(newline="") as f:
            reference = {(r["run"], int(r["update"])): tuple(int(r[k]) for k in fields)
                         for r in csv.DictReader(f)}
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "update", *fields])
        for arm in "AB":
            model = AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=torch.float32, attn_implementation="eager"
            ).cpu()
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError("Expected FP32 parameters")
            label = f"{args.seed}{arm}"

            def report(step):
                if step == 0 or step in STEPS:
                    key = (label if arm == "A" or step else "base", step)
                    if args.verify and weight_digest(model) != fingerprints[key]:
                        raise ValueError(f"Weight mismatch at {key}")
                    counts = evaluate(model, panel)
                    if args.verify and counts != reference[key]:
                        raise ValueError(f"Prediction count mismatch at {key}")
                    writer.writerow([*key, *counts])
                    f.flush()
                    print(label, step, [round(pct(n), 2) for n in counts], flush=True)

            if arm == "A":
                fit(model, examples["first"], tokens, "first", args.seed, lambda step: None)
            report(0)
            # fit constructs a fresh optimizer at the beginning of every stage.
            fit(model, examples["second"], tokens, "second", args.seed, report)
            del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Directory from data/model.json")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, help="A new CSV file, required for training")
    parser.add_argument("--verify", action="store_true", help="Require exact weights and counts at every checkpoint")
    args = parser.parse_args()
    if args.verify and args.seed is None:
        parser.error("--verify requires a training run with --seed and --out.")
    if (args.seed is None) != (args.out is None):
        parser.error("Supply both --seed and --out for training, or neither to check inputs only.")
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out file.")
    needed = MODEL["sha256"] if args.seed is not None else ["tokenizer.json"]
    missing = [name for name in needed if not (args.model / name).is_file()]
    if missing:
        parser.error("Missing from --model: " + ", ".join(missing))
    check_files()
    examples, tokens, panel = inputs(args.model)
    print(f"Checked {len(tokens)} training prompts, {len(panel)} evaluation prompts and all batch hashes.")
    if args.seed is not None:
        run_pair(args, examples, tokens, panel)
        if args.verify:
            print("Weights and counts matched at all 16 evaluations.")


if __name__ == "__main__":
    main()
