# platelet

A fast BPE tokenizer in pure, safe [Blood](https://blood-lang.org). It loads a Hugging Face
`tokenizer.json` and produces the same tokens as Hugging Face `tokenizers`.

Checked token-for-token on Qwen3, Llama 3, GPT-2, GPT-4o, DeepSeek V3, Mistral v3, Gemma 2, OLMo 2,
SmolLM2 and StarCoder2.

## Build

Needs Blood 0.0.19, Clang 16+ and a CPU with AVX2.

    blood build --opt=3 --lto=full

This writes `./platelet`, the test and benchmark program.

## Test

`benchmarks/data/tokenizer.json` (Qwen3) and `benchmarks/data/models/*.json` are not in git because they are large. Download
them from Hugging Face first. The saved output for the non-Qwen models lives in `benchmarks/data/models/truth/`, also not
in git. `benchmarks/rust-bench/target/release/platelet-bench benchmarks/data --tok MODEL.json --truth-dir benchmarks/data/models/truth/NAME --only-dump` creates it.

    ./platelet --verify-all                  # 7 models against saved Hugging Face output
    benchmarks/fuzz/run.sh 1                  # generated text against Hugging Face, every model
    benchmarks/fuzz/run.sh 1 --big            # same, with enough text to grow the caches

The fuzz script needs the Rust comparison program:

    RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path benchmarks/rust-bench/Cargo.toml

## Benchmark

The comparison runner, fuzz scripts, corpus and reference outputs live in `benchmarks/`.

    ./platelet --bench-1t TOKENIZER TEXT
    FASTOKENS_BPE_THREADS=1 benchmarks/rust-bench/target/release/platelet-bench --bench-1t TOKENIZER TEXT

`FASTOKENS_BPE_THREADS=1` matters: without it fastokens splits large texts across threads.

On texts of several MB, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` turns on huge pages and was 10-20%
faster on one thread for most models.
