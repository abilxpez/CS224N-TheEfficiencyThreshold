# The Context–Weight Tradeoff

This Stanford CS224N project compares in-context learning (ICL) with LoRA fine-tuning across NLP benchmarks. It measures how accuracy and inference latency change as more examples become available, helping practitioners weigh when to put examples in the prompt and when to train an adapter.

## Code samples

- [Dataset adapter](src/adapters/financial_phrasebank.py) converts Financial PhraseBank rows into a shared example format with stable IDs and text labels.
- [Few-shot split engine](src/splits.py) builds deterministic, nested subsets with optional label stratification so larger subsets can reuse the examples in smaller ones.
- [ICL benchmark](icl_execution.py) builds few-shot prompts, scores model responses, and logs accuracy, latency, and token usage.
- [LoRA benchmark](lora_execution.py) trains low-rank adapters and records training time, evaluation accuracy, latency, and GPU memory use.
- [Results visualization](plotting/plot_results_summary_two_row_median.py) reads saved benchmark records and plots median accuracy and latency by model size and example count.

## Demo the few-shot split engine

From the `abi_lopez/` directory, run the [split smoke tests](tests/test_splits.py) with Python 3.

```sh
python3 -m tests.test_splits
```

The tests use synthetic examples to check split sizes, nesting, and class allocation. Expect 12 `[PASS]` lines followed by `All tests passed.`

To see what the full pipeline writes, open the [16-example Financial PhraseBank split](splits_out/financial_phrasebank/N16_seed0.jsonl) and its [manifest](splits_out/financial_phrasebank/manifest.json).

## Detailed workflows

See the [original README](README_SPLITS.md) for split generation, dataset configuration, and the Google Cloud Storage workflow. The [split-generation entry point](scripts/make_splits/make_splits.py) defines the current command-line options.
