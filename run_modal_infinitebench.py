"""Run the confirmed four-task 128K InfiniteBench evaluation on Modal.

Accept the Llama 3.1 license on Hugging Face, then create a Modal secret:

    modal secret create huggingface HF_TOKEN=hf_...

Launch with ``modal run run_modal_infinitebench.py``. Prepared data and
line-buffered predictions live in Modal Volumes, so a later invocation resumes.
"""

import os
import subprocess
import time

import modal


APP_NAME = "statistical-cross-attention-infinitebench"
REPO_DIR = "/root/Statistical-Cross-Attention"
DATA_DIR = "/vol/data"
RESULTS_DIR = "/vol/results/llama-3.1-8b-instruct-max-idf-128k"
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
TASKS = ("longbook_sum_eng", "longbook_qa_eng", "longbook_choice_eng", "code_debug")

hf_cache = modal.Volume.from_name("statistical-cross-attention-hf-cache", create_if_missing=True)
artifacts = modal.Volume.from_name("statistical-cross-attention-infinitebench", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.10")
    .apt_install("build-essential", "git", "wget")
    .pip_install("ninja", "packaging", "wheel")
    .pip_install(
        "torch==2.3.1",
        "torchvision==0.18.1",
        "torchaudio==2.3.1",
        find_links="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        # Modal's package mirror provides 4.44.2, which remains in the
        # Llama-compatible 4.44.x series required by star_attention.
        "transformers==4.44.2",
        "accelerate>=0.30.0",
        "datasets",
        "evaluate",
        "rouge_score",
        "tqdm",
        "pyyaml",
        "nltk",
        "scipy",
    )
    .pip_install("flash-attn==2.6.3", extra_options="--no-build-isolation")
    .add_local_dir(
        ".",
        remote_path=REPO_DIR,
        copy=True,
        ignore=[".git", ".git/**", "dataset", "dataset/**", "results", "results/**", "__pycache__", "**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=24 * 60 * 60,
    secrets=[hf_secret],
    volumes={"/root/.cache/huggingface": hf_cache, "/vol": artifacts},
)
def evaluate(model_id: str = MODEL_ID) -> None:
    env = os.environ | {"HF_HOME": "/root/.cache/huggingface", "TOKENIZERS_PARALLELISM": "false"}
    prepared_dir = f"{DATA_DIR}/infinitebench_llama3_131072"
    subprocess.run(
        [
            "python", "infinitebench/data/prepare.py", "--save_dir", DATA_DIR,
            "--tokenizer_path", model_id, "--tokenizer_type", "hf",
            "--max_seq_length", "131072", "--model_template_type", "llama3",
            "--tasks", *TASKS,
        ],
        cwd=REPO_DIR,
        env=env,
        check=True,
    )
    # Persist preparation before committing expensive GPU time.  This makes a
    # later Modal invocation reuse the prepared 128K JSONL files.
    artifacts.commit()

    evaluation = subprocess.Popen(
        [
            "python", "run_prelim_infinitebench.py", "--model_path", model_id,
            "--data_dir", prepared_dir, "--results_dir", RESULTS_DIR,
        ],
        cwd=REPO_DIR,
        env=env,
    )
    # Prediction lines are buffered to the mounted Volume by the evaluator.
    # Snapshot them periodically so a local disconnect loses at most one
    # minute of work rather than the complete active task.
    while evaluation.poll() is None:
        time.sleep(60)
        artifacts.commit()
    if evaluation.returncode:
        raise subprocess.CalledProcessError(evaluation.returncode, evaluation.args)
    artifacts.commit()
    hf_cache.commit()


@app.local_entrypoint()
def main(model_id: str = MODEL_ID) -> None:
    evaluate.remote(model_id=model_id)
