"""Triage evaluation (project plan, Section 10.4).

Runs every vignette in cases.py through the real assistant (offline mode: rules + ML model + RAG, no LLM),
answering follow-up questions with the case's onset and severity, and reports:
  * weighted Cohen's kappa (linear and quadratic) between system and gold ESI levels
  * under-triage rate  (system less urgent than gold)  - target below 1%
  * over-triage rate   (system more urgent than gold)
  * emergency recall   (gold ESI 1-2 cases that reached the emergency workflow)
  * response time per assistant turn (mean, 95th percentile) - target below 2.5 s
Run from the backend folder:  python evaluation/evaluate_triage.py            (held-out set, the reported result)
                              python evaluation/evaluate_triage.py cases      (development set)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["LLM_PROVIDER"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import cohen_kappa_score, confusion_matrix  # noqa: E402

from app.ai.agent import run_turn  # noqa: E402
from app.ai.predictor import from_disk  # noqa: E402
from app.ai.rag import kb  # noqa: E402
from app.ai.schemas import CaseState  # noqa: E402
import importlib  # noqa: E402

CASE_SET = sys.argv[1] if len(sys.argv) > 1 else "holdout"   # holdout (reported) | cases (development)
CASES = importlib.import_module(f"evaluation.{'cases_holdout' if CASE_SET == 'holdout' else 'cases'}").CASES

OUT = Path(__file__).resolve().parent / "results"


def run_case(predictor, text: str, onset: float, severity: int) -> tuple[int, bool, list[float], str]:
    lang = "hi" if any("ऀ" <= ch <= "ॿ" for ch in text) else \
        "pa" if any("਀" <= ch <= "੿" for ch in text) else "en"
    state, times = CaseState(language=lang), []
    t0 = time.perf_counter()
    turn = run_turn(state, predictor, text=text)
    times.append(time.perf_counter() - t0)
    for _ in range(4):
        if turn.reply.kind != "question":
            break
        if turn.reply.input == "onset_severity":
            answer = {"onset_days": onset, "severity": severity}
        elif turn.reply.input == "pick_symptoms":
            answer = {"none": True}
        else:  # asked to describe symptoms again: nothing recognised, give severity/onset only
            answer = {"onset_days": onset, "severity": severity}
        t0 = time.perf_counter()
        turn = run_turn(turn.state, predictor, structured=answer)
        times.append(time.perf_counter() - t0)
    tri = turn.reply.triage
    level = tri.esi_level if tri else 3
    return level, bool(tri and tri.emergency), times, (tri.trigger_source if tri else "none")


def main() -> None:
    predictor = from_disk()
    kb.load()
    run_turn(CaseState(), predictor, text="warm up")  # first call loads indexes; not timed
    rows, gold, pred, times = [], [], [], []
    for text, onset, sev, g in CASES:
        level, emergency, t, source = run_case(predictor, text, onset, sev)
        gold.append(g)
        pred.append(level)
        times += t
        rows.append({"text": text, "gold": g, "system": level, "emergency": emergency, "decided_by": source,
                     "result": "correct" if level == g else ("UNDER-triage" if level > g else "over-triage")})

    n = len(CASES)
    under = [r for r in rows if r["system"] > r["gold"]]
    over = [r for r in rows if r["system"] < r["gold"]]
    exact = sum(r["system"] == r["gold"] for r in rows)
    within1 = sum(abs(r["system"] - r["gold"]) <= 1 for r in rows)
    high = [r for r in rows if r["gold"] <= 2]
    times_sorted = sorted(times)
    summary = {
        "cases": n,
        "cases_per_gold_level": dict(sorted(Counter(gold).items())),
        "weighted_kappa_linear": round(cohen_kappa_score(gold, pred, weights="linear"), 3),
        "weighted_kappa_quadratic": round(cohen_kappa_score(gold, pred, weights="quadratic"), 3),
        "exact_agreement": round(exact / n, 3),
        "within_one_level": round(within1 / n, 3),
        "under_triage_rate": round(len(under) / n, 3),
        "over_triage_rate": round(len(over) / n, 3),
        "emergency_recall_esi_1_2": round(sum(r["emergency"] for r in high) / len(high), 3),
        "response_time_mean_s": round(statistics.mean(times), 4),
        "response_time_p95_s": round(times_sorted[int(0.95 * (len(times_sorted) - 1))], 4),
        "assistant_turns_timed": len(times),
        "mode": "offline (rule engine + ML model + RAG, no LLM)",
    }
    cm = confusion_matrix(gold, pred, labels=[1, 2, 3, 4, 5]).tolist()

    summary["case_set"] = CASE_SET
    OUT.mkdir(exist_ok=True)
    (OUT / f"summary_{CASE_SET}.json").write_text(json.dumps({"summary": summary, "confusion_matrix_gold_rows_system_cols": cm},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / f"cases_results_{CASE_SET}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\nConfusion matrix (rows = gold ESI 1-5, columns = system ESI 1-5):")
    for lvl, row in zip(range(1, 6), cm):
        print(f"  gold {lvl}: {row}")
    if under:
        print("\nUnder-triaged cases:")
        for r in under:
            print(f"  gold {r['gold']} -> system {r['system']}: {r['text']}")


if __name__ == "__main__":
    main()
