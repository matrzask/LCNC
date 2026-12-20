"""Run one three-fragment domain pilot and print its Shapley attribution."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from domains import architecture_design, prompt_to_feature, requirements_engineering, test_generation
from core import lcnc
from core.lcnc import make_fragments, shap_attribution

DOMAINS = {
    "prompt-to-feature": prompt_to_feature,
    "requirements": requirements_engineering,
    "architecture": architecture_design,
    "testing": test_generation,
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("--samples", type=int, help="Coalitions per fragment; omit for exact Shapley")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", help="Override the Ollama model name")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Maximum generated tokens per coalition (default: 2048)")
    parser.add_argument("--output", type=Path, help="Path for the experiment record (default: results/runs/<unique name>.json)")
    args = parser.parse_args()

    if args.model:
        lcnc.MODEL = args.model
    lcnc.MAX_PREDICT_TOKENS = args.max_tokens
    domain = DOMAINS[args.domain]
    fragments = make_fragments(domain.FRAGMENTS)
    started_at = datetime.now(timezone.utc)
    output = args.output or Path("results/runs") / f"{args.domain}-{started_at:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "format_version": 1,
        "started_at": started_at.isoformat(),
        "domain": args.domain,
        "model": lcnc.MODEL,
        "max_predict_tokens": args.max_tokens,
        "temperature": 0.0,
        "thinking_enabled": False,
        "samples_per_fragment": args.samples,
        "seed": args.seed,
        "fragments": [{"id": fragment.id, "text": str(fragment)} for fragment in fragments],
        "coalitions": [],
        "completed": False,
    }

    def save_record():
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(output)

    def record_coalition(coalition):
        record["coalitions"].append(coalition)
        save_record()

    save_record()

    execution = {
        "generator_calls": 0,
        "generated_outputs": 0,
        "generator_exceptions": 0,
        "evaluation_calls": 0,
        "evaluation_exceptions": 0,
    }

    def tracked_generate(prompt):
        execution["generator_calls"] += 1
        try:
            result = domain.generate(prompt)
        except Exception:
            execution["generator_exceptions"] += 1
            raise
        execution["generated_outputs"] += int(result is not None)
        return result

    def tracked_evaluate(result):
        execution["evaluation_calls"] += 1
        try:
            return domain.evaluate(result)
        except Exception:
            execution["evaluation_exceptions"] += 1
            raise

    scores = shap_attribution(
        fragments,
        tracked_generate,
        tracked_evaluate,
        samples=args.samples,
        seed=args.seed,
        coalition_callback=record_coalition,
    )
    summary = {
        "domain": args.domain,
        "model": lcnc.MODEL,
        "max_predict_tokens": args.max_tokens,
        "thinking_enabled": False,
        "samples_per_fragment": args.samples,
        "execution": execution,
        "fragments": [
            {"id": fragment.id, "text": str(fragment), "attribution": scores[fragment.id]}
            for fragment in fragments
        ],
    }
    record["execution"] = execution
    record["attribution"] = scores
    record["completed"] = True
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_record()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Experiment record: {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
