# MMLU-Pro collection provenance

Run `python3 -B provenance/verify.py` from the release root with Python 3.11. This offline check compares the six-model roster, bank subject order and call counts, the 182 GLM reference records, and all 7,875 online calls. The calibration bank stores subject and position only, so its question identities cannot be independently checked from that bank alone.

`assignments.jsonl` lists 959 distinct analyzed items in collection order within each split. Calibration (252) and confirmation (182) use zero-based indices into the corresponding split in `data/bank.json.gz`. Online (525) follows the hash order in `live/online_protocol.json`. The pilot and unused reserves are excluded.

To reconstruct a prompt, obtain [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) under its distribution terms. Match the numeric part of `item_id` to `question_id`. Check the question with `question_hash` from `export_assignments.py`. For an assignment `a` and matching source row `row`, use the frozen functions from `prompt.py` as follows.

```python
from prompt import prompt_for, parse_answer
from export_assignments import question_hash

assert question_hash(row["question"]) == a["hash"]
options = [row["options"][i] for i in a["original_option_indices"]]
prompt = prompt_for({"question": row["question"], "options": options})
# parse_answer(reply) returns 0 through 9, or -1 for an invalid reply.
```

`roster.json` records the requested model IDs, routes, inference controls and historical prices in USD per million tokens for the original six-model bank. The online trial used the three models listed in its protocol. These files do not describe the later trials.

The authors generated the metadata with `python3 export_assignments.py STUDY OUT` and the numeric bank with `python3 export_bank.py STUDY OUT`. These exporters document the transformation from the private collection directory, which holds the original task text and call ledger. Public replay uses the released files directly and needs no provider credentials. The assignment exporter checks both frozen input digests and writes only the six named metadata fields and the reviewed roster.
