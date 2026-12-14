# Detailed reproduction guide

This archive supports replay of archived responses, audits of two prospective trials and analysis of a matched panel of inference settings. It also includes numerical observations from a new fixed reference and results for a separate four-option archive. All offline computations use CPUs. No API credentials, model downloads or provider calls are needed.

## Reproduce the main analyses

From the unzipped directory, use Python 3.11 and NumPy 2.4.6. For example, with uv installed, run the following command. The first run may download Python or NumPy if missing.

```sh
uv run --no-project --python 3.11 --with numpy==2.4.6 python reproduce.py
```

With those dependencies installed, `python reproduce.py` also works offline. The script verifies SHA-256 checksums before running and writes a new directory. Its optional first argument specifies an unused output path. Do not disable Python assertions. Exact stochastic equality can depend on NumPy and floating point libraries. For numerical differences compare the CSV rows and input hashes before interpreting the results.

## Files and units

- `data/bank.json.gz` holds numeric responses from MMLU-Pro revision b189ec765aa7ed75c8acfea42df31fdae71f97be, collected September 25, 2026. Each split records subjects and rows of model index, setting index, generation, question index, answer, upper and lower token cost in thousands. Indices start at zero. Missing answers are -1. Model names and menu order are in the same file. Each question was attempted separately twice per setting.
- `data/evaluation.json.gz` holds only the 182 evaluation answer keys. No calibration keys are needed. The program loads the evaluator separately. Policies use model signals, peers and costs. Only the accuracy calculations access the keys.
- `live/` contains the live protocol, decision trajectories and three audited tables for the 7,875 earlier attempts. The assignment file contains a gold column for evaluating accuracy. The audit recomputes probabilities, payments and budget outcomes from parsed records. It uses recorded charges and does not recreate provider responses.
- `joint/` provides the Python implementation. The intervention and controller code describe simulations on recorded responses. The interface recodes labels after inference. It neither changes prompts nor observes new model behavior.
- `expected/` contains the original numerical results. The 960 choices per rule and reward appear in all_profiles.csv. The nine choices and uncertainty bounds appear in selected.csv and bootstrap.json. The selection strings use one digit per model, including leading zeroes. The two learning methods, coded controls and reference rotations each have paths, frozen endpoints and summaries. The field identity refers to full forwarding by all controllers. Accuracy is a fraction. The field test_gain or test_max_gain measures utility in kilotoken equivalents. Intervention gains in intervention.json use score units. The NPZ files hold Monte Carlo evaluations conditional on fixed questions. No stream is an independent replication of the API collection.
- `expected/gpqa.json` records aggregate results, menu sizes, model identifiers and the SHA-256 digest of the original GPQA archive. `joint/gpqa.py` reads that separate archive. It is not redistributed here. For a public check use [aggregate counts](gpqa_counts/README.md). A fresh item-level rerun requires the matching authorized archive. The main replay is independent of it.

## Reference weights

The script also produces the following files.

- `weight_thresholds.csv` gives the strict threshold for each fixed model on each split, the most demanding configuration, and worst margins at the indicated weights. A blank threshold means the empirical strict incentive fails even at full weight. Signal −1 identifies the private-code test across the entire alphabet. The original-alphabet margins are row advantages. Private margins are score slopes. Their signs can be compared directly. Their magnitudes have different meanings.
- `weight_validation.json` reports the three-label exhaustive comparison and the uniform bootstrap calculations. The `private_upper_weight` column propagates the 163 pair-score bands. The `joint_lower_20` column is the more conservative direct sensitivity analysis, distinct from `joint_pair_lower_20`.
- `weighted_endpoints.csv` and `weighted_summary.csv` contain the no-code payments with 20, 50, 80 and 100 percent reference weight. The 20 percent arm reuses the centered anchor run. A reference at full weight determines each learner's payment but receives only one vote. `weight_quality.csv` reports paired accuracy differences from fixed minimum across the five treatments. The private contrast uses the exact unmodified outputs after checking that every policy row is identity.
- `gpqa.json` includes the ten reference comparisons for each of the 75-question splits. Models follow the recorded order. A null threshold is an infeasible uniform strict test in the sample. This does not imply a true population impossibility or a failure to learn forwarding.

## Additional tests

- The analysis plans in plans/ record the decisions made before running each extension. The original paper results were already known. There was no external preregistration.
- data/glm_reference.json contains one numerical GLM-5.3 response record per evaluation question in the exact order of the stored bank. Each record gives the public item identifier, original option indices in displayed order, SHA-256 digests of the frozen task and prompt, input byte count, parsed answer (A is 0, missing is −1), completion status and metering. The plan describes the messages. The engineering probe is outside the evaluation. The same response is paired with both original generations. reference_thresholds.csv compares the two reporting rules. The equal column is the worst margin at one sixth, and upper is the coded bootstrap limit. reference_audit.json checks completeness and metering. The post_hoc_completion field bounds the coded threshold over every possible assignment of labels to the 18 truncated outputs. This sensitivity check was added after collection.
- sparse_summary.csv and sparse_paired.csv describe random batch checks. Only the five learners vote. The prefix peer denotes a peer score on unchecked batches, and audit denotes zero payment on those batches. Costs include the reference at its check probability for evaluation. Training costs count the actual checked batches. sparse_minimum.csv omits the reference altogether. The paired intervals condition on the fitted policies.
- stream_summary.csv and stream_contrasts.csv describe learning without replacement on 525 separate questions. Workload and start values of all average over the underlying trajectories. The private contrast is against original labels with 100 percent reference weight. The file stream_rounds.csv.gz logs the sequence of actions, maps and predictions. The endpoints file gives each trajectory's outcomes. The prefix check reruns the first ten rounds after removing later rounds. Costs in dollars are conservative archived charges.
- The offline program verifies 32 CSV outputs including the full frozen policy tables for random checks and short workloads. The offline replay reads no question text or live API credentials.

## Prospective trial

The study in prospective/ used new API requests. The two planning files mentioned here are in plans/. This archive supports an offline audit of the actual decisions and the provider records. Reproduction requires no paid calls. No raw prompt, response text, model reasoning trace or account credential is included.

- prospective_plan.md and pilot_settings.json describe the protocol recorded before the benchmark requests, the setting check on four artificial items and the earlier compatibility probes. The protocol is a local commitment. There was no external preregistration. The mid-collection move from synchronous requests to asynchronous job submission and status retrieval changed the transport only. The first 256 voter assignments used synchronous calls. No trial request was repeated.
- assignments.json records public MMLU-Pro IDs, question and prompt hashes, shuffled option indices, display order and input reservations. The screening program select_new.py is included for inspection. Rebuilding the initial pool also requires the pinned benchmark, the old assignment file, the historical archive and exclusion logs. These are separate from the numerical audit.
- protocol.json and selection_manifest.json specify the random seed, dataset versions, code revisions and spending limits. The raw receipt digest in collection_lock.json identifies a private version containing job IDs. The exported meter.json replaces each provider job ID with its SHA-256 digest. The archive checksum file covers the exported version.
- Each voter plays one native service configuration per batch. A decoded report of −1 indicates a missing answer or a withheld report. In meter.json, mi=0 denotes GLM-5.3, mi=1 Kimi K2.6 and mi=2 Kimi K3. The a field identifies the action. The benchmark ledger counts one fresh request per played question, arm and model. The fee is in dollars and the controller receives token cost in thousands. A missing fee consumes the full reservation.
- audit_live.py checks random assignment, the per-batch reservation rule, prefix stopping, each service receipt and each committed report. analysis.py reruns the decisions from their own chronological history, verifies payments by ordered pairs and only then reads evaluation_labels.json. Actual endpoint availability, invoice settlement and provider internals cannot be reconstructed offline.
- live_summary.csv averages the workload rows. live_workloads.csv gives one row per workload and arm. live_deltas.csv pairs the private rule with each other rule. live_stats.json gives the primary sign-swap calculation. live_meter.csv counts attempts and observed costs by model and setting. The additional live_breakdown.json decomposes the outcome by common service and validity after collection. This decomposition was not prespecified. Only the comparison of private with original labels under peer payment was primary. See the definitions field for the denominators and diagnostic outcomes.

## Matched panel and second live trial

The follow-up uses the same service prices, parser, controller and pinned MMLU-Pro revision. The two local protocols are in plans/cap_plan.md and plans/identity_plan.md. The new evaluation files are isolated from feedback. All delivery denominators include failed attempts. The checks reconstruct outcomes from numerical records. They cannot verify original provider behavior or model training data.

- cap/ contains masked item assignments, seven receipts per question, the manifest, a digest of every replay decision and separate keys. The first 12 workloads are the fixed comparison. The four extension workloads are descriptive. cap_orders.py reconstructs slot assignments, price bounds and token limits. cap_audit.py verifies the ledger and the complete trajectory digest before loading keys. cap_replay.py implements the two paired high caps and crosses each with five starts and four rules. cap_game.py uses all reference calls for the empirical payment game. Only checked references enter the learner. cap_meter.csv summarizes service, cap_game.csv gives threshold and margin estimates, cap_policies.csv and cap_effects.csv report outcomes, and cap_test.json contains the exact randomization calculation.
- identity/ contains masked assignments for the second live trial with separate calls for each adaptive rule. live_identity.py reconstructs every decision, reservation, stopping point, report, check and payment. identity_audit.py also verifies the fixed-configuration controls and the remaining project allowance. identity_analysis.py writes identity_summary.csv, identity_workloads.csv and identity_stats.json. The latter partitions the difference in delivery by service and missing votes. The assignment denominator includes the full planned horizon, including all unserved batches. identity_controls.csv reports separate direct-call samples, with comparisons restricted to the common prefix. Rows with zero attempts correspond to planned samples for which even the first reservation would not fit.
- service_diagnostic.py adds two exploratory analyses after inspection of delivery. identity_reservations.csv asks whether a refused batch would still exceed the remaining allowance with earlier unknown charges set to zero, holding all actions fixed. cap_fallback.csv imposes the same allowance on the matched panel under the longer limit and identity start. It compares a permanent stop with a permanent switch to direct minimum after refusal. It never uses the unobserved continuation of a live arm.
- The budget ledger uses units of one hundred-millionth of a dollar. The panel and second live study shared 1,778,374,901 units after earlier work and a conservative reservation for interrupted synthetic compatibility checks. Booked totals include an upper bound for missing meters. The checks distinguish those totals from observed charges. The live policy meters count separate actual purchases. Replayed policies may use the same observations and their costs must not be added together.
- The masked assignment files omit prompts, free-form outputs, provider job identifiers and credentials. fresh5.py and live_select5.py document selection. Rebuilding the initial pools requires the benchmark, historical inputs and exclusion logs. New paid collection also requires an external request client. No network request is needed for either study in reproduce.py.

## Post hoc sensitivity checks

The two checks in `joint/sensitivity.py` reuse the first 12 workloads of the matched panel. Both were designed after inspection of the original results. The exploratory search included a menu of cyclic shifts alone before the broader menu below was chosen. Changes in the menu can affect both reporting and the choice of inference setting.

To run just these checks from the extracted archive with the same dependencies, use the following command.

```sh
python -m joint.sensitivity --data cap --out sensitivity-output --seed 42
```

- After two warm-up batches the restricted learner can retain its initial map, choose one of ten cyclic shifts (including identity) or withhold every answer. Ties within a setting follow that order, with smaller shifts first. Each voter uses only its own past feedback to compare the best map for each setting. The unrestricted learner chooses a report separately for each input label.
- Under checks alone (`arm=audit`), a reward of 160 at a check probability of 0.2 matches the expected gross incentive of a reward of 32 with every batch checked for a fixed policy and risk-neutral agent. Feedback frequency and variance differ. The comparison does not equalize expected peer payments. The original checks-only treatment pays at rate 32 on checked batches.

The 88 rows in `sensitivity.csv` cross the two high caps (512 and 3,072 output tokens), two starts (identity and perturbed pairs) and two spending rules with eleven treatments. Each menu has private, ordinary and three checks-only treatments. The shared minimum control always forwards both low-setting calls. All trajectories and spending decisions are fixed before loading the evaluation keys.

For `budgeted=True`, each arm has $0.45385884 per workload. The first batch whose reservation would exceed the remaining allowance ends the workload. Adaptive arms reserve the reference before the check draw. Only calls used count toward booked costs. The `served` column counts questions reached. Accuracy and kilotokens per assignment use all 576 assigned questions, so a stopped policy receives zero credit on unserved items. Each `credit_*` column gives expected correct answers out of 48 under uniform tie breaking. The `high_count` column counts individual high-setting decisions once per voter per served batch. The `replay_usd` column sums booked charges across the 12 workloads. These replays incur no additional provider charges.

The reproduction script verifies all 16 original fixed-horizon comparisons against `cap_policies.csv`. For the longer cap and identity start it also checks the stopped private, ordinary and minimum trajectories against the separate batch simulation in `cap_fallback.csv`.

## Optional four-option rerun

```sh
uv run --no-project --python 3.11 --with numpy==2.4.6 --with pandas==3.0.3 --with pyarrow==24.0.0 python -m joint.gpqa --archive /path/to/AAAI27_code_data_supplement.zip --out gpqa-output
```

The program verifies archive identity, model coverage, the historical seed-42 split, and agreement across independently stored answer keys. Raw benchmark text and provider logs are excluded. Results are exploratory. The same historical questions appeared in earlier analyses. Reference names, benchmark sources and analytic assumptions are documented in the article.
