"""Run every question in eval/questions.yaml several times and write the scorecard to eval/results.md.

Usage: python scripts/run_eval.py [--runs 3] [--only ITEM_ID ...]
"""
import argparse
import time
from datetime import date

import yaml

from patient_data_agent.agent import ask, build_agent
from patient_data_agent.config import LLM_MODEL, ROOT
from patient_data_agent.data import load_patients
from patient_data_agent.evaluation import score

PRICE_PER_MTOK = {"input_tokens": 0.10, "output_tokens": 0.50}  # Claude Haiku 5.5, USD


def run_item(agent, item: dict) -> dict:
    messages, started = [], time.time()
    for turn in item["turns"]:
        result = ask(agent, messages + [{"role": "user", "content": turn}])
        messages = result["messages"]  # full history with tool calls, as the app keeps it
    cost = sum(result["usage"][k] * p / 1e6 for k, p in PRICE_PER_MTOK.items())
    return {**result, "tools": [s["tool"] for s in result["steps"]], "seconds": time.time() - started, "cost": cost}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    items = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    items = [i for i in items if not args.only or i["id"] in args.only]
    df, agent = load_patients(), build_agent()

    rows, samples, total_cost = [], [], 0.0
    for item in items:
        runs = [run_item(agent, item) for _ in range(args.runs)]
        scores = [score(item, r["answer"], r["tools"], df) for r in runs]
        passed = sum(all(s.values()) for s in scores)
        total_cost += sum(r["cost"] for r in runs)
        rows.append(f"| {item['id']} | {passed}/{args.runs} | " + " | ".join(
            f"{sum(s[k] for s in scores)}/{args.runs}" for k in ("tool", "value", "mentions")) +
            f" | {sum(r['seconds'] for r in runs) / args.runs:.0f}s | ${sum(r['cost'] for r in runs) / args.runs:.4f} |")
        samples.append(f"### {item['id']}\n\n**Q:** {' / '.join(item['turns'])}\n\n**Tools:** {', '.join(runs[0]['tools']) or 'none'}\n\n{runs[0]['answer']}\n")
        print(rows[-1], flush=True)

    total_pass = sum(int(r.split("|")[2].split("/")[0]) for r in rows)
    report = [f"# Assistant evaluation ({date.today()}, {LLM_MODEL}, {args.runs} runs per question)", "",
              f"**{total_pass}/{len(items) * args.runs} runs passed every check.** Total cost of this evaluation: ${total_cost:.2f}.", "",
              "Checks: the expected tool was used; the expected number (computed from the table) appears in the answer; "
              "required phrases appear and forbidden ones don't. Questions and checks: `eval/questions.yaml`.", "",
              "| Question | All checks | Tool | Value | Mentions | Avg time | Avg cost |", "|---|---|---|---|---|---|---|",
              *rows, "", "## One answer per question (first run)", "", *samples]
    (ROOT / "eval" / "results.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\n{total_pass}/{len(items) * args.runs} runs passed; cost ${total_cost:.2f}; written to eval/results.md")


if __name__ == "__main__":
    main()
