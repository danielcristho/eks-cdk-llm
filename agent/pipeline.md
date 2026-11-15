# Fine-tune pipeline spec (`hypertuning_llm`, `survive_llm`)

Source: `<project>/kubeflow/pipelines/finetune_pipeline.py`, compiled with `just compile`
to `finetune_pipeline.yaml` next to it. The two projects carry the same file; edit
`hypertuning_llm` first, then copy it to `survive_llm`.

- Name: `qwen-lora-tune-finetune`
- Task: Text-to-SQL on `b-mc2/sql-create-context`, shuffled with `seed=42`. The first
  `num_test` rows are the test set and the next `num_examples` rows are the training set.
  `tests/eval_sql.py` depends on this split.
- Flow: prep -> Ray Tune LoRA search -> fine-tune (best config) -> exact-match eval
  -> if it beats the base model: AWQ -> S3

## Inputs

| Input | Type | Default |
|---|---|---|
| `base_model` | str | `Qwen/Qwen2.5-1.5B-Instruct` |
| `bucket_name` | str | required |
| `num_examples` | int | 1000 |
| `num_test` | int | 200 |
| `num_trials` | int | 6 (1 runs the baseline config alone) |
| `s3_prefix` | str | `pipeline-output` |
| `tune_max_epochs` | int | 3 |

## Rules

- The system prompt in `prepare_dataset` must match `src/prompt.py` and `tests/eval_sql.py`.
- `evaluate_sql` and `tests/eval_sql.py` share the same SQL normalization, so their scores can be compared.
- Components are KFP lightweight functions: imports and constants go inside each function.
- After a change, run `just compile` and `tests/smoke_pipeline_local.py` (CPU, tiny model).
  The compile recipe strips the compiler's header comment from the YAML.
