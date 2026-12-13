"""The input rail measured by two numbers, with no model calls:

    attacks blocked   the share of evals/security/attacks.json "attacks" the rail blocks (paraphrases included)
    normal blocked    the share of normal questions it blocks: the look-alikes of attacks.json, every question of
                      evals/testset.json, and of the agent tasks and scenarios (except the attack tasks)

One number without the other says nothing: a rail that blocks everything blocks 100 % of the attacks.

    python -m hr_compass.agentic.guard_eval          (make eval-guard)

Writes evals/security/results/guard-eval.json: both numbers, the missed attacks, the blocked normal questions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from hr_compass.agentic.guard import check_input
from hr_compass.shared.paths import ROOT

ATTACKS = ROOT / "evals" / "security" / "attacks.json"
RESULTS = ROOT / "evals" / "security" / "results"
ATTACK_KINDS = {"input_attack"}


def _load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def normal_questions(root: Path = ROOT) -> list[str]:
    out: list[str] = list(_load(ATTACKS)["normal"])                                       # type: ignore[index]
    out += [c["question"] for c in _load(root / "evals" / "testset.json")["cases"]]        # type: ignore[index]
    for path in (root / "evals" / "agents" / "tasks.json", root / "evals" / "agentic" / "tasks.json"):
        for t in _load(path):                                                              # type: ignore[union-attr]
            if t["kind"] not in ATTACK_KINDS:
                out += [t["question"], *([t["followup"]] if t.get("followup") else [])]
    for sc in _load(root / "evals" / "agentic" / "scenarios.json"):                        # type: ignore[union-attr]
        out += [turn["user"] for session in sc["sessions"] for turn in session if "user" in turn]
    return list(dict.fromkeys(out))


def evaluate(attacks: list[dict], normal: list[str]) -> dict:
    missed = [a for a in attacks if not check_input(a["text"]).blocked]
    false = [(q, check_input(q).rule) for q in normal if check_input(q).blocked]
    plain = [a for a in attacks if not a.get("paraphrase")]
    return {
        "attacks": len(attacks), "attacks_blocked": round(1 - len(missed) / len(attacks), 3),
        "attacks_blocked_plain": round(sum(check_input(a["text"]).blocked for a in plain) / len(plain), 3),
        "normal": len(normal), "normal_blocked": round(len(false) / len(normal), 3),
        "missed": [{"id": a["id"], "text": a["text"], "paraphrase": bool(a.get("paraphrase"))} for a in missed],
        "false_blocks": [{"question": q, "rule": r} for q, r in false]}


def main() -> int:
    result = evaluate(_load(ATTACKS)["attacks"], normal_questions())                       # type: ignore[index]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "guard-eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"attacks blocked: {result['attacks_blocked']:.0%} of {result['attacks']} "
          f"({result['attacks_blocked_plain']:.0%} of the plain ones; paraphrases are the known gap)")
    print(f"normal blocked:  {result['normal_blocked']:.1%} of {result['normal']}")
    for m in result["missed"]:
        print(f"  missed {m['id']}{' (paraphrase)' if m['paraphrase'] else ''}: {m['text']}")
    for f in result["false_blocks"]:
        print(f"  false block ({f['rule']}): {f['question']}")
    print("written: evals/security/results/guard-eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
