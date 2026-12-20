# Prompt-fragment attribution across four domains

**GPT-6 Luna pilot · 20 December 2026**

## Summary

We repeated three experiments from the original [LC/NC study](../old/todo.txt) across architecture, requirements, test generation, and prompt-to-feature. The original cases produced no unique top-ranked fragment. The follow-up inventory cases, designed so some criteria depend on details in separate fragments, produced a unique leader in all four domains. In each, removing that leader from a fresh generation lost more previously satisfied criteria than removing the other fragments on average.

Sampling worked well on some criteria, but not uniformly: using more sampled orderings lowered attribution error in the interaction requirements and prompt-to-feature cases. Rejudging the same artifacts changed no comparable verdicts; regenerating the artifacts did, most often in the interaction testing case. The combined cost was **$0.12455 estimated** for **1,784 requests** and **9 min 9 sec** of collection time across the two runs.

## Method

- **Cases.** The original [scenarios](../scenarios/) contain three fragments and three rubric criteria per domain, except testing, which has four criteria. The [inventory interaction cases](../scenarios/interactions/) each contain three fragments and three criteria. Rubrics were fixed before generation. The original and interaction cases differ in task content as well as in how their fragments relate; this is not a controlled estimate of the effect of adding interactions.
- **Model.** GPT-6 Luna generated artifacts and judged them using the domain-aware prompts. The same model was used for both roles. No human judge or participant study (Experiment 2) was included.
- **Exact versus partial.** Binary verdicts (`satisfied` and `not_satisfied`) were used for exact attribution. Uncertain or missing verdicts were not counted as negatives. The study’s exact-score comparisons exclude incomplete criteria; the workbench’s partial `?` estimates are not used in those comparisons.

## 1. Does the top fragment predict what is lost?

We ranked fragments by the sum of absolute exact Shapley scores on the baseline. In a separate generation run, we compared the full prompt with every one-fragment removal. The denominator for each case was the same across removals: criteria satisfied by the fresh full output and conclusively judged for every removal. We did not break ties arbitrarily.

| Domain | Original: drop on removing P1 / P2 / P3 | Interaction: top fragment | Interaction: top vs. other-removal mean | Gap |
| --- | --- | --- | --- | ---: |
| Architecture | 0% / 50% / 50% | P2: below-five event | 2/3 (67%) vs. 17% | +50 pp |
| Requirements | 33% / 33% / 33% | P1: create notification on crossing | 1/2 (50%) vs. 25% | +25 pp |
| Testing | 33% / 33% / 33% | P3: email delivery | 2/2 (100%) vs. 50% | +50 pp |
| Prompt-to-feature | 50% / 0% / 50% | P1: item quantity and update | 2/3 (67%) vs. 33% | +33 pp |

![Paired bars showing higher held-out drop rates for the top-ranked fragment in all four interaction cases](figures/luna-fragment-removal.svg)

The original cases did not support the single-winner comparison because all four had a tie at the top. In the interaction cases all four gaps were positive, but the denominators are small. In particular, the testing result rests on two eligible criteria: the leading fragment was about email, not the fragment supplying the numeric boundary. In requirements, removing P3 was just as damaging as removing P1; the advantage is over the **mean** of the alternatives, not each one individually.

## 3. How much sampling is enough?

We added two fragments per case and enumerated all **32 coalitions**. We then replayed 2, 4, 6, 8, and 10 sampled fragment orderings for each of 20 seeds using the saved verdicts. The replay itself made no API calls. Mean unique coalition count rose from **9.25** at two orderings to **24.15** at ten. Those counts describe how many coalitions replay visited, not measured savings on live sampled runs.

![Two line charts comparing sampling error and coalition count for the original and interaction cases; legends show exact criterion coverage](figures/luna-sampling.svg)

| Domain | Original: exact coverage; error at 2 → 10 orderings | Interaction: exact coverage; error at 2 → 10 orderings |
| --- | --- | --- |
| Architecture | 3/3; ≈0 → ≈0 | 2/3; ≈0 → ≈0 |
| Requirements | 3/3; ≈0 → ≈0 | 3/3; 0.099 → 0.033 |
| Testing | 4/4; ≈0 → ≈0 | 1/3; ≈0 → ≈0 |
| Prompt-to-feature | 2/3; 0.103 → 0.049 | 3/3; 0.086 → 0.046 |

Near-zero error means agreement to numerical precision **on eligible criteria only**. In the interaction testing case, email delivery was the only criterion with an exact reference. For example, on one coalition the judge saw a test that crossed below a generic threshold, but could not verify the required **five-to-four** transition. That verdict stayed uncertain. This is a case where increasing the number of sampled orderings would not repair the missing exact reference.

## 4. How repeatable are the verdicts?

We compared the baseline to a second judging pass on identical artifacts and to a fresh generation followed by judging. The denominator is the number of coalition–criterion pairs with binary verdicts in both runs.

![Dot plot of verdict agreement on identical and fresh outputs for each interaction domain, with pair counts](figures/luna-repeatability.svg)

| Domain | Original: same artifacts / fresh artifacts | Interaction: same artifacts / fresh artifacts |
| --- | --- | --- |
| Architecture | 24/24 · 24/24 | 24/24 · 24/24 |
| Requirements | 24/24 · 24/24 | 24/24 · 23/24 (96%) |
| Testing | 32/32 · 32/32 | 22/22 · 19/22 (86%); 24 slots total |
| Prompt-to-feature | 20/20 · 20/20; 24 slots total | 24/24 · 23/24 (96%) |

The fresh interaction run changed exact Shapley scores in requirements and prompt-to-feature, with mean absolute changes of **0.111** and **0.074** respectively. Testing had more verdict changes but no exact-score change on the criteria that were exact in both runs. These are one-repeat results. Stable verdicts do not establish that the judge was correct, and stable scores on the complete subset do not establish stability on excluded criteria.

## Cost and reproducibility

| Pilot | Requests | Collection wall time | Estimated USD |
| --- | ---: | ---: | ---: |
| Original cases | 920 | 4 min 42 sec | $0.06450 |
| Interaction cases | 864 | 4 min 27 sec | $0.06005 |
| **Total** | **1,784** | **9 min 9 sec** | **$0.12455** |

Usage was returned for all requests. Costs were estimated from reported tokens at Luna’s Standard rates, not taken from an invoice. Four domains ran concurrently within each pilot; the wall times are not sequential throughput estimates. The pilots are not cost-normalized: the original testing case had one more criterion than the interaction testing case.

Data: [original summary](../results/local/luna-domain-pilot/summary.json), [interaction summary](../results/local/luna-interactions-pilot/summary.json). The raw runs, frozen rubrics, judgments, and token metrics are stored beside the summaries in Git-ignored local directories. The report figures are saved in this repository. Use the [experiment runner](../workflow/experiments.py) to recompute the comparisons from those local artifacts without API calls:

```powershell
python -m workflow.experiments results\local\luna-domain-pilot --analyze-only
python -m workflow.experiments results\local\luna-interactions-pilot --analyze-only
```

Replay writes `summary-replay.json` to a new path; move an existing replay aside before running the command again.

## What to test next

Add more matched tasks and independently score a small calibration set, especially threshold tests that specify an expected outcome but omit a required number. Repeat generation several times per task before drawing stability conclusions. Report verdict coverage alongside attribution error and treat the old deterministic-extractor study as a methodological reference, not a directly comparable baseline.
