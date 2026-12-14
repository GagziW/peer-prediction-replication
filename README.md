# High effort and lost information in peer prediction for language model agents

**Leon Witt and Lucy Klinger** · Replication materials · [Version 1.0.0](https://github.com/GagziW/peer-prediction-replication/tree/v1.0.0)

An agent chooses how much to compute and what to tell its peers. We study when agreement rewards preserve the incentive to compute but allow useful distinctions to disappear. The two prospective trials compare ordinary labels with private codes under equal spending limits. The observed differences have opposite signs.

[Visual overview](figures/summary.pdf) · [Experimental protocols](methods/protocols.pdf) · [Reproduction guide and data dictionary](REPRODUCTION.md) · [Collection provenance](provenance/README.md)

## Run the checks

Download the [versioned ZIP](https://github.com/GagziW/peer-prediction-replication/archive/refs/tags/v1.0.0.zip) and extract it. Run these commands from its root with [uv](https://docs.astral.sh/uv/). Only interpreter and dependency installation may need a network connection. The checks run on a CPU without credentials or paid requests.

~~~sh
uv run --no-project --python 3.11 --with numpy==2.4.6 python reproduce.py replay-output
uv run --no-project --python 3.11 --with numpy==2.4.6 python -m gpqa_counts
uv run --no-project --python 3.11 python -B provenance/verify.py
uv run --no-project --python 3.11 python figures/check_values.py replay-output
~~~

With Python 3.11 and NumPy 2.4.6 already installed, the same commands work starting at `python`. Keep assertions enabled. The first command verifies `SHA256SUMS`, creates an unused output directory, replays the analyses with seed 42 and checks 32 CSV tables plus numerical results. For a repeat, supply a fresh directory name to the first and fourth commands. The second command checks aggregate GPQA results. The last two check collection metadata and plotted values.

## What can be reproduced

| Study | Public inputs and code | What to check |
| --- | --- | --- |
| Six-model response bank | [Numerical data](data/), [collection metadata](provenance/), [implementation](joint/) | 17,360 recorded calls, 960 setting profiles per convention and reward, unilateral deviations and recovery |
| Earlier live comparison | [Protocol and decision records](live/) | 7,875 attempts with fixed forwarding |
| Interventions and adaptive learning | [Analysis programs](joint/), [study plans](plans/), [results](expected/) | Payoff calculations, reference weights, coding, checks, learning paths and endpoints |
| Prospective trial 1 | [Masked records and receipts](prospective/), [summary](expected/live_summary.csv) | 256 assignments over eight workloads |
| Matched generation limits | [Response panel](cap/), [sensitivity results](expected/sensitivity.csv) | 576 planned assignments, 192 additional assignments and 88 exploratory replay conditions |
| Prospective trial 2 | [Masked records and receipts](identity/), [summary](expected/identity_summary.csv) | 320 assignments over five workloads, including coverage and ties |
| GPQA Main | [Aggregate counts and code](gpqa_counts/), [reference results](expected/gpqa.json) | 30,720 profiles per convention and reward, paired accuracy and stored bootstrap distributions |

[Figure sources](figures/) use TikZ. From that directory compile `overview.tex`, `workflow.tex`, `separation.tex` and `outcomes.tex` with pdfLaTeX, then `summary.tex`. In the workflow, the percentages denote scoring probabilities. The answer key enters only at evaluation. The plans describe local commitments, without external registration. The matched replay and sensitivity analyses reuse recorded answers.

## Scope and data sources

The offline workflow reconstructs choices, feedback, spending and evaluation from the recorded calls. It cannot recreate stochastic provider responses. Collection programs may require private inputs, provider access and paid services. The commands above do not invoke those services. This release omits benchmark question text and options, unrestricted free-form responses, private provider logs, account identifiers and credentials.

- [MMLU-Pro](https://doi.org/10.57967/hf/2439), Wang et al., TIGER-Lab. The [dataset card](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) lists the MIT license. The study uses revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`. We supply derived assignment metadata, numerical reports, token accounting and evaluation labels. The provenance guide explains the option ordering and the limits of checking identities from the bank alone.
- [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa), Rein et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed historical responses into aggregate frequency tables, token totals, paired correctness counts and bootstrap frequencies. No question-level GPQA data or keys are included. The [aggregate replay](gpqa_counts/README.md) cannot perform fresh item resampling. The optional item-level audit requires the exact restricted response archive.

The benchmark terms apply to their respective materials. This repository contains additional provenance and aggregate checks beyond the numerical supplement. Cite this version using [CITATION.cff](CITATION.cff).
