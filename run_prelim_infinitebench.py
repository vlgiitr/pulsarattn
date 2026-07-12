"""Single-GPU InfiniteBench evaluation for Statistical Cross-Attention.

Evaluates the official En.Sum, En.QA, En.MC, and Code.Debug samples one at a
time while keeping one Llama model resident on the GPU. Inputs are prepared by
``infinitebench/data/prepare.py``. Predictions are flushed after every sample
and resume by index after a stopped Modal run.
"""

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, Iterable, List

import torch

from infinitebench.evaluate_responses import get_score_one
from model import StarAttentionModel


TASKS = ("longbook_sum_eng", "longbook_qa_eng", "longbook_choice_eng", "code_debug")
TOKENS_TO_GENERATE = {
    "longbook_sum_eng": 1200,
    "longbook_qa_eng": 40,
    "longbook_choice_eng": 40,
    "code_debug": 5,
}


def read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def completed_indices(path: Path) -> set[int]:
    return set() if not path.exists() else {int(row["index"]) for row in read_jsonl(path)}


def score(path: Path, task: str) -> Dict[str, float | int]:
    predictions = read_jsonl(path)
    total = sum(get_score_one(row["pred"], row["outputs"], task) for row in predictions)
    return {"score": total / len(predictions) if predictions else 0.0, "num_samples": len(predictions)}


def run_task(model: StarAttentionModel, samples: Iterable[dict], task: str, output_path: Path) -> Dict[str, float | int]:
    done = completed_indices(output_path)
    pending = [sample for sample in samples if int(sample["index"]) not in done]
    model.max_new_tokens = TOKENS_TO_GENERATE[task]
    print(f"\n>>> {task}: {len(done)} complete, {len(pending)} remaining")
    with output_path.open("a", encoding="utf-8", buffering=1) as output:
        for ordinal, sample in enumerate(pending, 1):
            print(f"    [{ordinal}/{len(pending)}] index={sample['index']}", flush=True)
            result = model(prompt_context=sample["input_context"], prompt_query=sample["input_query"])
            output.write(
                json.dumps(
                    {
                        "index": sample["index"],
                        "pred": result["text"][0],
                        "input_context": sample["input_context"],
                        "input_query": sample["input_query"],
                        "outputs": sample["outputs"],
                        "length": sample.get("length", -1),
                    }
                )
                + "\n"
            )
            reset_cuda()
    result = score(output_path, task)
    print(f"    {task}: {result['score']:.4%} ({result['num_samples']} samples)")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--block_size", type=int, default=16384)
    parser.add_argument("--summary_chunks", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=32)
    parser.add_argument("--sink_size", type=int, default=64)
    parser.add_argument("--anchor_block_size", type=int, default=-1)
    parser.add_argument("--max_seq_length", type=int, default=131072)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    if args.block_size * 8 != args.max_seq_length:
        raise ValueError("This evaluator is configured for exactly eight equal context blocks.")
    if args.summary_chunks * args.chunk_size != args.block_size // 8:
        raise ValueError("summary_chunks * chunk_size must equal 12.5% of block_size.")

    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    configuration = vars(args) | {"summary_method": "max_idf", "position_mode": "sparse", "discard_summary_kv": True}
    (results_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

    model = StarAttentionModel(
        path=args.model_path,
        block_size=args.block_size,
        anchor_block_size=args.anchor_block_size,
        max_new_tokens=TOKENS_TO_GENERATE[args.tasks[0]],
        summary_chunks=args.summary_chunks,
        chunk_size=args.chunk_size,
        summary_method="max_idf",
        sink_size=args.sink_size,
        discard_summary_kv=True,
        position_mode="sparse",
    )
    scores: Dict[str, Dict[str, float | int]] = {}
    for task in args.tasks:
        data_file = data_dir / f"{task}.jsonl"
        if not data_file.exists():
            raise FileNotFoundError(f"Prepared data file not found: {data_file}")
        scores[task] = run_task(model, read_jsonl(data_file), task, results_dir / f"{task}.jsonl")
        (results_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        reset_cuda()


if __name__ == "__main__":
    main(parse_args())
