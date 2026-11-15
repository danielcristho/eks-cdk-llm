import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hypertuning_llm.kubeflow.pipelines.finetune_pipeline import (  # noqa: E402
    evaluate_sql,
    finetune_lora,
    prepare_dataset,
    tune_hyperparams,
)

TINY_MODEL = "yujiepan/qwen2.5-tiny-random"


class Artifact:
    def __init__(self, path):
        self.path = path


def main():
    bucket = os.environ.get("HT_TEST_BUCKET", "eks-llm-pipeline-model-bucket")
    work = tempfile.mkdtemp(prefix="ht-smoke-")

    dataset = Artifact(os.path.join(work, "dataset.jsonl"))
    test = Artifact(os.path.join(work, "test.jsonl"))
    prepare_dataset.python_func(dataset_out=dataset, test_out=test, num_examples=40, num_test=8)
    first = json.loads(open(test.path).readline())
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]

    report = Artifact(os.path.join(work, "trials.md"))
    best = tune_hyperparams.python_func(
        dataset_in=dataset, trials_report=report, bucket_name=bucket,
        base_model=TINY_MODEL, num_trials=2, max_epochs=2,
    )
    print("best config:", best)
    assert best.lora_r in (8, 16, 32)
    assert best.lora_alpha in (16, 32, 64)
    assert 5e-5 <= best.learning_rate <= 5e-4
    report_text = open(report.path).read()
    assert report_text.count("\n") >= 3, "trials report should have a header plus one row per trial"
    assert "baseline" in report_text, "pipeline_llm defaults should run as one of the trials"

    model = Artifact(os.path.join(work, "model"))
    finetune_lora.python_func(
        dataset_in=dataset, model_out=model, bucket_name=bucket, base_model=TINY_MODEL, epochs=1,
        lora_r=best.lora_r, lora_alpha=best.lora_alpha, learning_rate=best.learning_rate,
    )
    assert os.path.exists(os.path.join(model.path, "config.json")), "merged model was not saved"

    eval_report = Artifact(os.path.join(work, "eval.md"))
    scores = evaluate_sql.python_func(
        test_in=test, model_in=model, eval_report=eval_report, bucket_name=bucket, base_model=TINY_MODEL,
    )
    print("scores:", scores)
    assert 0 <= scores.base_accuracy <= 1 and 0 <= scores.model_accuracy <= 1
    assert "exact match" in open(eval_report.path).read()
    print("SMOKE_OK", work)


if __name__ == "__main__":
    main()
