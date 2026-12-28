"""Optional CPU replay of one training order with the pinned local weights."""
import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

import train
from lookup import NUMBERS, batches, questions, sha
from .panels import (CITY_ORDER, COPY, DATA, ORDERS, REFERENCES, RESULTS, SWAPS, TIMING,
                     VISITS, assignments, check_files, copy_order, load_block, load_panels)
from .scoring import margin

NUMBER_IDS = torch.tensor(sorted(NUMBERS.values()))


def copy_prompt(table, index):
    order = copy_order(table.date, index)
    pairs = ", ".join(f"{table.cities[i]}= {table.highs[i]}" for i in order)
    return f"Highs: {pairs}\nCity: {table.cities[index]}\nValue:"


def first_stage(original, arm, tokens, tokenizer):
    if arm not in "CLE":
        return original
    result = {}
    for table in train.load_tables()["first"]:
        for i, q in enumerate(questions(table)):
            if arm == "C":
                slot = CITY_ORDER.index(table.cities[i])
                q = replace(q, target=q.candidates[slot])
            else:
                slot = i if arm == "L" else copy_order(table.date, i)[0]
                q = replace(q, prompt=copy_prompt(table, i), target=q.candidates[slot])
                tokens[q.key] = tokenizer.encode(q.prompt, add_special_tokens=False).ids
            result[q.key] = q
    return result


def check_schedule(run, examples, tokens, stage):
    with (DATA / "batches.csv").open() as f:
        saved = next(r for r in csv.DictReader(f) if (r["run"], r["stage"]) == (run, stage))
    order = batches(examples, stage, int(run[:-1]))
    uniform = run.endswith("D") and stage == "first"
    labels = {key: q.candidates if uniform else q.target for key, q in examples.items()}
    records = [sha(str([(k, tokens[k], labels[k]) for k in batch])) for batch in order]
    if (sha(json.dumps(order)) != saved["order_sha256"] or
            sha("\n".join(records)) != saved["tokens_sha256"]):
        raise ValueError(f"Batch mismatch: {run} {stage}")


def make_panel(tables, tokenizer, layout="common", reverse=False):
    # Columns always follow the table before any query-specific permutation.
    prefixes, targets = [], []
    for table in assignments(tables, "common" if layout == "vary" else layout):
        for direction in ([False, True] if reverse else [False]):
            for i, q in enumerate(questions(table, reverse=direction)):
                text = copy_prompt(table, i) if layout == "vary" else q.prompt
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                if len(ids) != 25 or any(ids.count(t) != 1 for t in q.candidates):
                    raise ValueError(f"Unexpected tokenization at {table.date}")
                prefixes.append(ids)
                targets.append(q.candidates)
    return torch.tensor(prefixes), torch.tensor(targets)


def fit_uniform(model, examples, tokens, seed):
    # As in train.fit, but spread the target mass over all four readings.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
    for keys in batches(examples, "first", seed):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        x = torch.tensor([tokens[k] for k in keys])
        choices = torch.tensor([examples[k].candidates for k in keys])
        z = model(x, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        loss = -F.log_softmax(z, dim=1).gather(1, choices).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def hidden(model, panel):
    model.eval()
    return torch.cat([model.gpt_neox(x, use_cache=False).last_hidden_state[:, -1:].contiguous()
                      for x in panel[0].split(128)])


@torch.no_grad()
def project(h, w, panel, interleaved=True):
    rows = []
    for chunk, ids in zip(h.split(128), panel[1].split(128), strict=True):
        logits = F.linear(chunk, w)[:, 0]
        rows.append((logits.gather(1, ids), logits.argmax(1),
                     NUMBER_IDS[logits[:, NUMBER_IDS].argmax(1)]))
    z, top, num = [torch.cat(v).numpy() for v in zip(*rows)]
    if not interleaved:
        return dict(scores=z.reshape(512, 4, 4), top=top.reshape(512, 4),
                    number=num.reshape(512, 4))
    z = z.reshape(512, 2, 4, 4)
    top = top.reshape(512, 2, 4)
    return dict(scores=z[:, 0], top=top[:, 0], number=num.reshape(512, 2, 4)[:, 0],
                reverse=top[:, 1], reverse_scores=z[:, 1])


def check_arrays(label, calculated, expected, index):
    for key, values in calculated.items():
        if not np.array_equal(values, expected[label + "_" + key][index]):
            raise ValueError(f"Score mismatch: {label} {key} at index {index}")


def check_precision(run, states, heads, panel, archive):
    """Keep the FP32 model fixed. Recompute only the last dot product in FP64."""
    with (RESULTS / "precision.csv").open() as f:
        records = {(int(r["hidden"]), int(r["head"])): r for r in csv.DictReader(f) if r["run"] == run}
    with (RESULTS / "near_ties.csv").open() as f:
        cases = {(int(r["hidden"]), int(r["head"]), int(r["table"])): r
                 for r in csv.DictReader(f) if r["run"] == run}
    mask = torch.arange(len(panel[0])) % 8 < 4
    ids = panel[1][mask]
    low, high = {}, {}
    for i, h in enumerate(SWAPS):
        hidden_rows = states[h][mask, 0].numpy().astype(float)
        for j, w in enumerate(SWAPS):
            projection_rows = heads[w][ids].numpy().astype(float)
            scores = np.einsum("ih,ijh->ij", hidden_rows, projection_rows)
            low[h, w] = margin(archive["swap_scores"][3*i + j])
            high[h, w] = margin(scores.reshape(512, 4, 4))
    for (h, w), d in records.items():
        ok32, ok64 = low[h, w] > 0, high[h, w] > 0
        flip32 = ok32 != (low[h, h] > 0)
        flip64 = ok64 != (high[h, h] > 0)
        counts = [ok32.sum(), ok64.sum(), (ok32 != ok64).sum(),
                  flip32.sum(), flip64.sum(), (flip32 & flip64).sum()]
        keys = ["success32", "success64", "different", "flips32", "flips64", "overlap"]
        if counts != [int(d[k]) for k in keys]:
            raise ValueError(f"Precision recount differs in {run}, hidden {h}, projection {w}")
        delta = np.abs(low[h, w] - high[h, w]).max()
        if abs(delta - float(d["max_gap_diff"])) > 1e-9:
            raise ValueError(f"Maximum margin change differs in {run}, hidden {h}, projection {w}")
        for table in np.flatnonzero(flip32 | flip64):
            case = cases.pop((h, w, table))
            gaps = [low[h, h][table], low[h, w][table], high[h, h][table], high[h, w][table]]
            keys = ["native_gap32", "swap_gap32", "native_gap64", "swap_gap64"]
            np.testing.assert_allclose(gaps, [float(case[k]) for k in keys], atol=1e-9, rtol=0)
    if cases:
        raise ValueError(f"Extra near-tie records for {run}: {list(cases)}")
    if len(records) != 9:
        raise ValueError(f"Missing precision records for {run}")


def replay(path, group, seed, arms, check_only):
    for name, digest in train.MODEL["sha256"].items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong pinned file: {name}")
    torch.set_num_threads(10)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    examples, tokens, _ = train.inputs(path)
    panels = load_panels()
    panel = make_panel(panels[group], tokenizer, reverse=True)
    layouts = ("reorder", "transfer") if group == "main" else ("vary",) if group == "copy" else ()
    other = {k: make_panel(panels[group], tokenizer, layout=k) for k in layouts}
    if group == "main":
        other["calibration"] = make_panel(panels["calibration"], tokenizer)
    archive = load_block(group, seed)
    with (DATA / "states.csv").open() as f:
        fingerprints = {(r["run"], int(r["update"])): r["weights_sha256"] for r in csv.DictReader(f)}
    visits = (0, 128) if group == "copy" else VISITS
    ordinary_rows = {}
    for arm in arms:
        run = f"{seed}{arm}"
        first = first_stage(examples["first"], arm, tokens, tokenizer)
        if arm != "B":
            check_schedule(run, first, tokens, "first")
        check_schedule(run, examples["second"], tokens, "second")
        if check_only:
            print(run, "inputs and batches match")
            continue
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32, attn_implementation="eager").cpu()
        if arm == "D":
            fit_uniform(model, first, tokens, seed)
        elif arm != "B":
            train.fit(model, first, tokens, "first", seed, lambda _: None)
        w = model.get_output_embeddings().weight
        switch = w.detach().index_select(0, NUMBER_IDS)
        states, heads = {}, {}

        @torch.no_grad()
        def record(step):
            if arm == "N":
                # Restore only these output rows after AdamW. Keep all optimizer moments.
                w.index_copy_(0, NUMBER_IDS, switch)
            if step not in visits:
                return
            if train.weight_digest(model) != fingerprints[run, step]:
                raise ValueError(f"Weight mismatch: {run} at update {step}")
            i = visits.index(step)
            h = hidden(model, panel)
            check_arrays(arm, project(h, w, panel), archive, i)
            if arm == "A" and step in SWAPS:
                states[step], heads[step] = h, w.clone()
            if group == "timing":
                if arm == "T":
                    ordinary_rows[step] = w.index_select(0, NUMBER_IDS)
                alternate = w.clone()
                alternate.index_copy_(0, NUMBER_IDS, switch if arm == "T" else ordinary_rows[step])
                values = project(h, alternate, panel)
                values.pop("reverse_scores")  # City rows are identical in this substitution.
                check_arrays("P" if arm == "T" else "Q", values, archive, i)
                del alternate
            for layout, data in other.items():
                if layout in ("reorder", "transfer") and step != 128:
                    continue
                result = project(hidden(model, data), w, data, interleaved=False)
                if layout == "vary":
                    check_arrays(arm + "_var", result, archive, i)
                else:
                    target = archive[arm + "_" + layout]
                    if layout == "calibration":
                        target = target[i]
                    if not np.array_equal(result["scores"], target):
                        raise ValueError(f"{layout} mismatch: {run} at {step}")
            print(run, step, "weights and scores match", flush=True)

        record(0)
        train.fit(model, examples["second"], tokens, "second", seed, record)
        if arm == "A":
            for i, state in enumerate(SWAPS):
                for j, head in enumerate(SWAPS):
                    scores = project(states[state], heads[head], panel)
                    check_arrays("swap", {k: scores[k] for k in ("scores", "top", "number")},
                                 archive, 3 * i + j)
            check_precision(run, states, heads, panel, archive)
            print(run, "all nine projections, precision counts and near ties match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("group", choices=("main", "timing", "copy"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--arm", help="Restrict a main or copying run to one arm")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs without training")
    args = parser.parse_args()
    valid = {"main": ORDERS, "timing": TIMING, "copy": COPY}[args.group]
    if args.seed not in valid and not (args.seed in REFERENCES and args.group != "copy"):
        parser.error("Seed is outside the requested experiment")
    arms = {"main": "ABCD", "timing": "TN", "copy": "LE"}[args.group]
    if args.group == "main" and args.seed in REFERENCES:
        arms = "A"
    if args.arm is not None:
        if args.group == "timing" or args.arm not in tuple(arms):
            parser.error("A timing pair must be run together. Choose one valid arm otherwise.")
        arms = args.arm
    missing = [name for name in train.MODEL["sha256"] if not (args.model / name).is_file()]
    if missing:
        parser.error("Missing from --model: " + ", ".join(missing))
    check_files()
    replay(args.model, args.group, args.seed, arms, args.check_only)
