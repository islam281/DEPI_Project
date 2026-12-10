"""Summarize agent_token_usage lines from the server log (no provider calls).

Usage:
    python scripts/token_report.py docs/server.log
    python scripts/token_report.py docs/server.log \
        --price gpt-6-luna=0.10,0.01,0.50 --price gpt-6.1-terra=1.00,0.10,5.00

--price MODEL=INPUT,CACHED_INPUT,OUTPUT gives USD per 1M tokens for one model and
may be repeated; take the numbers from the provider's official pricing page.
--price-in/--price-cached/--price-out apply to every model without its own --price.
Assumed usage conventions (OpenAI-style): input includes cached tokens and output
includes reasoning tokens. A model without any price is counted in tokens only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import re

FIELDS = ("calls", "errors", "input", "cached", "output", "reasoning")
# Tolerate console line wrapping (Tee-Object wraps long lines at window width).
ENTRY = re.compile(r"agent_token_(usage|total)\s+(.*?reasoning=\d+)", re.S)


def read_text(path):
    raw = Path(path).read_bytes()
    # PowerShell Tee-Object may write UTF-16; the server itself writes UTF-8.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")


def fields(body):
    return dict(part.split("=", 1) for part in " ".join(body.split()).split() if "=" in part)


def parse(text):
    """Return per-row totals and one record per question (rows logged before its total)."""
    rows = defaultdict(lambda: dict.fromkeys(FIELDS, 0))
    questions, pending = [], []
    for match in ENTRY.finditer(text):
        pairs = fields(match.group(2))
        if match.group(1) == "total":
            questions.append({"escalated": pairs.get("escalated", "no") == "yes",
                              "cache_hit": pairs.get("answer_cache") == "hit", "rows": pending})
            pending = []
            continue
        counts = {name: int(pairs.get(name, 0) or 0) for name in FIELDS}
        key = (pairs.get("role", "?"), pairs.get("node", "?"), pairs.get("model", "?"))
        for name in FIELDS:
            rows[key][name] += counts[name]
        pending.append((key[2], counts))
    return rows, questions


def parse_prices(args):
    prices = {}
    for item in args.price or ():
        model, _, numbers = item.partition("=")
        values = [float(value) for value in numbers.split(",")]
        if not model or len(values) != 3:
            raise SystemExit(f"--price must look like MODEL=IN,CACHED,OUT (got {item!r})")
        prices[model.strip()] = tuple(values)
    default = (args.price_in, args.price_cached, args.price_out)
    return prices, default if all(value is not None for value in default) else None


def cost(model, counts, prices, default):
    price = prices.get(model, default)
    if price is None:
        return None
    price_in, price_cached, price_out = price
    fresh = max(0, counts["input"] - counts["cached"])
    return (fresh * price_in + counts["cached"] * price_cached + counts["output"] * price_out) / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--price", action="append", help="MODEL=IN,CACHED,OUT (USD per 1M)")
    parser.add_argument("--price-in", type=float)
    parser.add_argument("--price-cached", type=float)
    parser.add_argument("--price-out", type=float)
    args = parser.parse_args()
    prices, default = parse_prices(args)

    rows, questions = parse(read_text(args.log))
    if not rows:
        print("No agent_token_usage lines found.")
        return
    priced = all(cost(model, counts, prices, default) is not None for (_, _, model), counts in rows.items())
    weight = ((lambda model, counts: cost(model, counts, prices, default)) if priced
              else (lambda model, counts: counts["input"] + counts["output"]))
    total_weight = sum(weight(model, counts) for (_, _, model), counts in rows.items()) or 1

    print(f"questions={len(questions)}  share_by={'cost' if priced else 'tokens (a model has no price)'}")
    header = (f"{'role':16} {'node':28} {'model':16} {'calls':>5} {'err':>4} {'input':>9} "
              f"{'cached':>8} {'output':>8} {'share':>6}" + (f" {'usd':>8}" if priced else ""))
    print(header)
    for (role, node, model), counts in sorted(rows.items(), key=lambda item: -weight(item[0][2], item[1])):
        line = (f"{role:16} {node[:28]:28} {model[:16]:16} {counts['calls']:5d} {counts['errors']:4d} "
                f"{counts['input']:9d} {counts['cached']:8d} {counts['output']:8d} "
                f"{100 * weight(model, counts) / total_weight:5.1f}%")
        if priced:
            line += f" {cost(model, counts, prices, default):8.4f}"
        print(line)
    print("-" * len(header))

    if not (priced and questions):
        return
    per_question = [(item["escalated"], sum(cost(model, counts, prices, default)
                                            for model, counts in item["rows"])) for item in questions]
    escalated = [usd for flag, usd in per_question if flag]
    normal = [usd for flag, usd in per_question if not flag]
    total = sum(usd for _, usd in per_question)
    print(f"total_usd={total:.4f}  per_1000_questions_usd={1000 * total / len(per_question):.2f}")
    print(f"escalated={len(escalated)}/{len(per_question)} ({100 * len(escalated) / len(per_question):.0f}%)")
    hits = sum(item["cache_hit"] for item in questions)
    print(f"answer_cache_hits={hits}/{len(questions)} ({100 * hits / len(questions):.0f}%, cost 0)")
    if normal:
        print(f"normal_question_usd={sum(normal) / len(normal):.5f}")
    if escalated:
        print(f"escalated_question_usd={sum(escalated) / len(escalated):.5f}")


if __name__ == "__main__":
    main()
