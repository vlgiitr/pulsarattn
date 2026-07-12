## InfiniteBench Benchmark

The code in this directory is adapted from the original [InfiniteBench repository](https://github.com/OpenBMB/InfiniteBench) and evaluates the Pulsar Attention method described in [*Dropping the Anchor*](https://openreview.net/forum?id=uCthChFfbe), accepted at the ICML 2026 AdaptFM Workshop.

### Confirmed Llama 3.1 8B evaluation

`run_prelim_infinitebench.py` evaluates all official samples for En.Sum,
En.QA, En.MC, and Code.Debug (`longbook_sum_eng`, `longbook_qa_eng`,
`longbook_choice_eng`, and `code_debug`) sequentially with one model kept on
the GPU. Its fixed configuration is:

- 128K maximum sequence length split into eight 16,384-token blocks;
- Max-IDF summaries, 64 chunks of 32 tokens each (2,048 tokens = 12.5% of a block);
- 64-token attention sink, sparse positions, and discarded summary KV states.

Prepare just these four official datasets, then run the evaluator:

```bash
python infinitebench/data/prepare.py \
  --save_dir dataset \
  --tokenizer_path meta-llama/Llama-3.1-8B-Instruct \
  --max_seq_length 131072 \
  --model_template_type llama3 \
  --tasks longbook_sum_eng longbook_qa_eng longbook_choice_eng code_debug

python run_prelim_infinitebench.py \
  --model_path meta-llama/Llama-3.1-8B-Instruct \
  --data_dir dataset/infinitebench_llama3_131072 \
  --results_dir results/infinitebench-llama-3.1-8b-max-idf-128k
```

The preparer truncates over-length examples by removing the middle of the
context, following the branch's original implementation. It preserves every
official sample row, but examples above the Llama 3.1 128K limit are therefore
not evaluated in full.

For Modal, accept the Llama license on Hugging Face, create a secret containing
`HF_TOKEN`, and run `modal run run_modal_infinitebench.py`. The runner requests
one A100 80GB GPU and stores prepared data, predictions, scores, and the model
cache in named Modal Volumes so later runs resume safely.
