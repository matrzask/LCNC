# Shapley attribution in software engineering

The second-semester scope is in [TODO-Shapley-IO.md](TODO-Shapley-IO.md):
attribute prompt fragments to generated requirements, architecture components,
test cases, and agent actions or artifacts. The agent example evaluates all
eight subsets of three prompt fragments from the same initial repository state.

## Active files and references

| Path | Purpose |
| --- | --- |
| [TODO-Shapley-IO.md](TODO-Shapley-IO.md) | Professor's next steps, preserved unchanged. |
| [core/lcnc.py](core/lcnc.py) | Shared Ollama/JSON utilities, fragment IDs and generic exact or sampled Shapley attribution. |
| [domains/prompt_to_feature.py](domains/prompt_to_feature.py) | First-semester LC/NC generator and 18-feature evaluator. |
| [domains/requirements_engineering.py](domains/requirements_engineering.py) | Requirement generation and outcome evaluator. |
| [domains/architecture_design.py](domains/architecture_design.py) | Component architecture generation and outcome evaluator. |
| [domains/test_generation.py](domains/test_generation.py) | Test-case generation and outcome evaluator. |
| [workflow/](workflow/) | Scenario and staged CLI commands for generation, LLM judging, and attribution. |
| [old/milestones/](old/milestones/) | Archived pilot runner and plotting helpers. |
| [projects/](projects/) | Professor-provided example projects, documentation, presentations and original submission archives. |
| [articles/](articles/) | Professor-provided article and presentation. |
| [old/](old/) | First-semester experiments, refinement UI, report source, original TODO and result snapshots. See its [archive notes](old/README.md). |

## Independent evaluation workflow

### Scenario workflow

A scenario combines a domain, prompt fragments and human-provided criteria.
Examples for all four domains are in [scenarios/](scenarios/). `criteria` may be
an empty list to use only model-generated proposals. Each criterion has an ID,
description, positive and negative conditions, and `explicit`, `inferred` or
`exploratory` category. Criteria in examples are starting points for review.

```powershell
python -m workflow scenario-flow scenarios\architecture.json --directory results\local\example --generator-model qwen3.5:4b --judge-model qwen3.5:4b
python -m workflow scenario-attribution results\local\example\evaluation.json --run results\local\example\run.json --rubric results\local\example\rubric.json --per-criterion --output results\local\example\attribution.json
```

The directory must not already exist. It contains a scenario snapshot,
coalition responses (`run.json`), proposed criteria, the frozen rubric, and
LLM judgments (`evaluation.json`). The rubric combines scenario criteria and
model proposals. IDs prefixed with `human:` indicate who authored a criterion,
not who judged it. To judge a rubric without adding proposals, use the staged
`judge` command below. `--allow-raw` lets the judge assess unvalidated artifacts
and records that status.

If the flow stops after completing `run.json` but before writing proposed
criteria, `--resume` reuses that run after checking the scenario matches. It
does not overwrite later-stage files or resume partial model judgments.

`--per-criterion` calculates exact Shapley values when all verdicts are binary.
For an incomplete criterion, it averages the available marginal contributions
using their original Shapley weights, normalized over pairs with two conclusive
verdicts. Missing and `uncertain` judgments are not scored as zero. Fragments
may use different pairs, so these estimates are not exact or necessarily
additive. Without this flag, any incomplete criterion blocks the entire attribution. The attribution command also reads archived combined
evaluations, using only their LLM judgments. See
[LLM_SHAPLEY_REPORT.md](LLM_SHAPLEY_REPORT.md) for the pilot results.

### Staged workflow

Run from the repository root using the project Python environment. The
workflow uses `requests` and Ollama at `http://localhost:11434`; the default
model is configured in [core/lcnc.py](core/lcnc.py).

```powershell
python -m workflow generate architecture --output results\local\run.json --model qwen3.5:4b
python -m workflow criteria --run results\local\run.json --output results\local\criteria.json --model qwen3.5:4b
```

Review or edit the proposed criteria before judging. You can also skip
`criteria` and pass your own rubric, for example an edited copy of
[scenarios/architecture.json](scenarios/architecture.json).
`--include-exploratory` asks for possible output features that are not necessarily
requirements.

```powershell
python -m workflow judge --run results\local\run.json --criteria results\local\criteria.json --output results\local\evaluation.json --model qwen3.5:4b
python -m workflow attribution --run results\local\run.json --criteria results\local\criteria.json --evaluation results\local\evaluation.json --output results\local\attribution.json
```

Keep the run and criteria files unchanged after judging: their hashes bind the
evaluation to its inputs. To compare criterion definitions by ID (not semantic
equivalence), use `compare-criteria`, optionally with an explicit `--mapping`.
`python -m workflow flow architecture --directory results\local\auto` runs
all four stages without pausing for edits. Outputs are not overwritten.

## GPT-6 Luna benchmark

Ollama remains the default. To run the same workflow synchronously on the
OpenAI Responses API, put your key in the Git-ignored `.env` file at the
repository root as `OPENAI_API_KEY=your-key` on its own line. A non-empty
`OPENAI_API_KEY` environment variable takes precedence. Do not commit the key.
Put the provider and metrics flags before the subcommand:

```powershell
python -m workflow --provider openai --metrics results\local\luna-metrics.json scenario-flow scenarios\architecture.json --directory results\local\luna-architecture
```

Only use prompts and artifacts you are authorized to send to OpenAI.
The OpenAI provider uses `gpt-6-luna` with reasoning effort `none`, no batching,
and `store: false`. The CLI prints total elapsed time, summed HTTP request
latency, usage and estimated USD; `--metrics` also saves per-request details.
Use fresh output paths for each run. The estimate uses
[standard Luna token rates](https://developers.openai.com/api/docs/models/gpt-6-luna)
with cached-input discounts and long-context adjustments. It is not an invoice:
requests without reported usage, cache-write surcharges and regional premiums
are not included. Inspect `evaluation.json` for missing or failed judgments.

## Local web workbench

From the repository root, using the project Python environment:

```powershell
python -m pip install -r requirements-web.txt
python -m workflow.web
```

Open <http://127.0.0.1:5000>. Choose **Ollama** and enter an installed model
name, or choose **OpenAI · GPT-6 Luna** with the key already configured on the
server. The browser never receives the key. Use **View saved architecture run**
to inspect the results without making model calls.

Enter one prompt fragment per line, then write, import, or generate criteria.
Generated suggestions are editable before submission. The workbench caps exact
runs at five fragments and twelve criteria and shows the request count before
submission. Runs execute one at a time in the background. The results show
signed attribution, verdicts, evidence, and the empty-prompt baseline, and can
be exported as JSON. A `?` marks a partial estimate; click the cell to see
which comparisons were usable. A dash means no usable comparison. Luna runs
show measured time and estimated API cost.

Rubric proposals and judging share domain-specific guidance. For test
generation, a criterion should ask what the test scenario exercises and
what its expected result checks, not whether the application implements the
behavior or whether the tests pass.

The local server saves job artifacts under `results/local/web/`, which Git
ignores. Keep it on loopback; it is not intended for public or multi-user
hosting. Leave the server running while jobs execute.

## Automated domain pilot

See the [Luna pilot report](reports/LUNA_PILOT_REPORT.md) for results and charts
comparing the original and interaction cases.

Run experiments 1 (held-out fragment removal), 3 (offline permutation replay
against exact attribution), and 4 (judge-only and end-to-end repeatability)
with the supplied scenario rubrics. Experiment 2 requires participants and is
not included. The pilot uses synchronous Luna calls, up to 272 requests per
domain, with a 768-output-token limit per request. It uses only the checked-in
example prompts and their generated artifacts. Review these inputs before
running on an API account.

```powershell
python -m workflow.experiments results\local\luna-domain-pilot
python -m workflow.experiments results\local\luna-domain-pilot --analyze-only
python -m workflow.experiments results\local\luna-interactions-pilot --case interactions
```

Collection commands require a new output directory and save scenario snapshots,
raw runs, frozen rubrics, judgments, usage, and `summary.json`. `--analyze-only`
recomputes the comparison from any completed directory without API calls and
writes `summary-replay.json`. The [interaction cases](scenarios/interactions/)
use synthetic inventory prompts where some criteria depend on details supplied
by different fragments, including a split boundary rule in test generation. Tied top
fragments are not arbitrarily broken in the drop-rate comparison. Estimates
based on incomplete verdicts are excluded from exact-reference comparisons;
coverage is reported separately.

## Historical experiments

The [first milestone report](FIRST_MILESTONE_REPORT.md) documents deterministic
pilot scores. The [second milestone report](SECOND_MILESTONE_REPORT.md) documents
the earlier assistant review. Their saved results and historical reports remain
available, but new runs use only the LLM judge. Put disposable outputs under
`results/local/`, which Git ignores.
