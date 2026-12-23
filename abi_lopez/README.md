# The Context–Weight Tradeoff

This Stanford CS224N project compares in-context learning (ICL) with LoRA fine-tuning across NLP benchmarks. It measures how accuracy and inference latency change as more examples become available, helping practitioners weigh when to put examples in the prompt and when to train an adapter.

## Code samples

- [ICL benchmark](icl_execution.py) loads benchmark data from Hugging Face, builds few-shot prompts, and logs accuracy, latency, and token usage.
- [GSM8K ICL evaluation](gsm8k_icl_cot.py) builds chain-of-thought prompts and scores extracted numeric answers.
- [LoRA benchmark](lora_execution.py) trains low-rank adapters and records training time, evaluation accuracy, latency, and GPU memory use.
- [Prompt scaling analysis](plotting/export_icl_prompt_scaling_csv.py) summarizes how prompt length and truncation vary with the number of examples.
- [Results visualization](plotting/plot_results_summary_two_row_median.py) reads saved benchmark records and plots median accuracy and latency by model size and example count.

## Run the ICL benchmark

From the `abi_lopez/` directory, run this with an authenticated Modal CLI and a Modal secret named `hf-token` containing an `HF_TOKEN` with access to the configured Hugging Face models.

```sh
modal run icl_execution.py
```

The runner starts a B200 GPU job on Modal. The current configuration loads RAFT's ADE Corpus from Hugging Face and evaluates Llama 3 and Qwen3 models at example budgets of 16, 32, 64, 128, and 256. It prints benchmark progress and saves a JSONL checkpoint and per-model PDF reports in the `icl/` directory of the `reft-reports` Modal volume.

For an example of the output, see the [checked-in ICL results](final_results/icl_results.jsonl).

## Detailed workflows

See the [original README](README_SPLITS.md) for the standalone split-generation workflow, dataset configuration, and Google Cloud Storage uploads. The [split-generation entry point](scripts/make_splits/make_splits.py) defines its command-line options.
