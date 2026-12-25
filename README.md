# platelet

A fast BPE tokenizer in pure, safe [Blood](https://blood-lang.org). It loads a Hugging Face
`tokenizer.json` and produces the same tokens as Hugging Face `tokenizers`.

Checked token-for-token on Qwen3, Llama 3, GPT-2, GPT-4o, DeepSeek V3, Mistral v3, Gemma 2, OLMo 2,
SmolLM2 and StarCoder2.

## Use it

Needs Blood 0.0.19, Clang 16+ and a CPU with AVX2.

There are no tagged releases yet, so add platelet at a commit (the full 40-character SHA):

    blood pkg add github:bansalarnav/platelet@COMMIT_SHA --caps=Fs
    blood pkg lock

`Fs` lets it read `tokenizer.json`.

```blood
namespace app

pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio } fails { platelet.LoadError, std.sys.IoError } {
    let tok = platelet.Tokenizer.from_file("tokenizer.json")?

    let ids = tok.encode("Hello, world!")
    let text = tok.decode(ids)
    std.sys.Stdio.write_out("${ids.len()} tokens: $text\n")?

    // Reuse one session when encoding many texts.
    let sess = platelet.Session.new()
    for doc in ["first document", "second document"] {
        let doc_ids = tok.encode_with_session(doc, mut sess)
        std.sys.Stdio.write_out("$doc: ${doc_ids.len()} tokens\n")?
    }
    0u8
}
```

Then check and build it:

    blood check
    blood build --opt=3 --lto=full -o app

### API

| Call | Returns | Notes |
| --- | --- | --- |
| `Tokenizer.from_file(path)` | `Tokenizer` | Fails with `LoadError { msg }`. |
| `Tokenizer.from_json_bytes(data)` | `Tokenizer` | Same, for a `tokenizer.json` already in memory. |
| `Session.new()` | `Session` | Caches the tokens of words it has already seen. |
| `tok.encode(data)` | `Vec<u32>` | No cache. Fine for a one-off. |
| `tok.encode_with_session(data, mut sess)` | `Vec<u32>` | Use this for many texts, or long ones. |
| `tok.encode_with_session_into(data, mut sess, mut out)` | nothing | Appends to `out`. Call `out.clear()` first to reuse the buffer. |
| `tok.decode(ids)` | `str` | Replaces invalid UTF-8. |
| `tok.decode_bytes(ids)` | `Vec<u8>` | The raw bytes. |

`data` can be a `str` or UTF-8 bytes.

- Encoding always adds the tokens the model's post-processor asks for, such as a leading BOS. There is no switch to
  turn that off.
- Special tokens written in the text, such as `<|im_end|>`, become their special token IDs. Keep that in mind with
  untrusted input.
- Decoding keeps special tokens in the output and skips IDs outside the vocabulary.
- Use a session with one tokenizer only, because its cache holds that tokenizer's IDs. With threads, share the
  `Tokenizer` and give each thread its own `Session`.

The other `pub` functions are internals and the thread pools used by the benchmarks.

## Test

platelet is a library, so you only need this part to work on it. Tests and benchmarks share one program, in
`benchmarks/blood-bench/`. This builds it as `./platelet`:

    blood build platelet_bench.main --opt=3 --lto=full -o platelet

`benchmarks/data/tokenizer.json` (Qwen3) and `benchmarks/data/models/*.json` are not in git because they are large. Download
them from Hugging Face first. The saved output for the non-Qwen models lives in `benchmarks/data/models/truth/`, also not
in git. `benchmarks/rust-bench/target/release/platelet-bench benchmarks/data --tok MODEL.json --truth-dir benchmarks/data/models/truth/NAME --only-dump` creates it.

    ./platelet --verify-all                  # 7 models against saved Hugging Face output
    benchmarks/fuzz/run.sh 1                  # generated text against Hugging Face, every model
    benchmarks/fuzz/run.sh 1 --big            # same, with enough text to grow the caches

The fuzz script needs the Rust comparison program:

    RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path benchmarks/rust-bench/Cargo.toml

## Benchmark

Qwen3, MB/s, higher is better. Each number is the median of five runs, measured on 24 December 2026.

| Workload | platelet | fastokens 0.3.7 | HF tokenizers 1.0 |
| --- | ---: | ---: | ---: |
| Short prompt, 229 B | **181** | 79 | 51 |
| Code, 16 KB | **425** | 197 | 129 |
| Long context, 262 KB | 318 | 320 | 94 |
| Multilingual, 34 KB | **145** | 138 | 52 |
| 64 documents, 128 KB, one at a time | **302** | 238 | 118 |
| 64 documents, 128 KB, multi-threaded | **937** | 393 | 106 |
| 64 documents, 1 MB, multi-threaded | **1731** | 902 | 308 |
| Decode, 262 KB | **766** | 26 | 207 |

Loading `tokenizer.json` took 173 ms, against 1778 ms for fastokens and 1453 ms for HF tokenizers.

- These ran on a shared 12-core AMD EPYC VM with 8 MB of L3. Runs varied a lot, the multi-threaded ones most, so treat
  gaps under about 10% as ties.
- Caches are warm: each text is encoded repeatedly with the same session. Without a session, platelet ran the code
  file at about 72 MB/s and the long context at about 65 MB/s in one of those runs.
- platelet used 6 threads for the multi-threaded rows. The other two used their defaults. fastokens also splits a
  single text over 64 KB across threads, so its long context number is not single-threaded.

Large files are harder. This is an 8 MB mix of code and docs, median MB/s, measured on 23 December 2026:

| Model | platelet, 1 thread | fastokens, 1 thread | platelet, multi | fastokens, multi |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 | 160 | 151 | **707** | 512 |
| Llama 3 | 172 | 181 | **672** | 565 |
| DeepSeek V3 | 149 | **175** | **518** | 419 |
| OLMo 2 | 175 | 180 | 575 | **763** |
| GPT-2 | 125 | **185** | 482 | **726** |

GPT-2 on large files is the clearest loss.

### Run it yourself

The comparison runner, fuzz scripts, corpus and reference outputs live in `benchmarks/`.

    ./platelet                                                     # the Qwen3 table, platelet
    benchmarks/rust-bench/target/release/platelet-bench             # the Qwen3 table, the other two

For one text on one thread:

    ./platelet --bench-1t TOKENIZER TEXT
    FASTOKENS_BPE_THREADS=1 benchmarks/rust-bench/target/release/platelet-bench --bench-1t TOKENIZER TEXT

`FASTOKENS_BPE_THREADS=1` matters: without it fastokens splits large texts across threads.

On texts of several MB, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` turns on huge pages and was 10-20%
faster on one thread for most models.

## License

[MIT](LICENSE)
