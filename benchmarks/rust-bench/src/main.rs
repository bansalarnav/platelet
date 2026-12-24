use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use tokenizers::{DecodeOptions, EncodeOptions};

fn median(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

fn p95(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    let idx = (xs.len() * 95) / 100;
    xs[idx.min(xs.len() - 1)]
}

fn bench_single<F>(warmup: usize, samples: usize, iters_per_sample: usize, mut f: F) -> (f64, f64, usize)
where
    F: FnMut() -> usize,
{
    let mut last_toks = 0usize;
    for _ in 0..warmup {
        last_toks = black_box(f());
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..iters_per_sample {
            last_toks = black_box(f());
        }
        let dt = t0.elapsed().as_nanos();
        times.push(dt / (iters_per_sample as u128));
    }
    let med_ns = median(times.clone()) as f64;
    let p95_ns = p95(times) as f64;
    (med_ns, p95_ns, last_toks)
}

fn write_u32_le(path: &str, ids: &[u32]) {
    let mut buf = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, &buf).expect("write u32 file");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // --bench-1t TOKENIZER TEXT [ITERS]: warm fastokens encode, prints best and median.
    // For a true single-thread number set FASTOKENS_BPE_THREADS=1. RAYON_NUM_THREADS=1 is not enough:
    // fastokens has its own pool and splits single documents over 64 KiB across threads.
    if args.get(1).map(String::as_str) == Some("--bench-1t") {
        let ft = match fastokens::Tokenizer::from_file(Path::new(&args[2])) {
            Ok(f) => f,
            Err(e) => {
                println!("fastokens unsupported ({e:?})");
                return;
            }
        };
        let text = fs::read_to_string(&args[3]).unwrap();
        let iters: usize = args.get(4).map_or(1000, |s| s.parse().unwrap());
        let t = Instant::now();
        let mut toks = black_box(ft.encode_with_special_tokens(&text, true).unwrap().len());
        let first = t.elapsed().as_nanos();
        for _ in 0..3 {
            toks = black_box(ft.encode_with_special_tokens(&text, true).unwrap().len());
        }
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            toks = black_box(ft.encode_with_special_tokens(black_box(&text), true).unwrap().len());
            times.push(t.elapsed().as_nanos());
        }
        let mbs = |ns: u128| text.len() as f64 * 1e3 / ns as f64;
        let best = *times.iter().min().unwrap();
        println!("fastokens first={:.1} best={:.1} med={:.1} MB/s toks={toks}", mbs(first), mbs(best), mbs(median(times)));
        return;
    }

    let data_dir = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/../data").to_string());
    let dump_truth = args.iter().any(|a| a == "--dump-truth");
    let mut tok_path = format!("{data_dir}/tokenizer.json");
    let mut truth_dir = format!("{data_dir}/truth");
    let mut only_dump = false;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--tok" && i + 1 < args.len() {
            tok_path = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--truth-dir" && i + 1 < args.len() {
            truth_dir = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--only-dump" {
            only_dump = true;
            i += 1;
        } else {
            i += 1;
        }
    }

    let t0 = Instant::now();
    let hf = tokenizers::from_file(&tok_path).expect("load hf tokenizers");
    let hf_load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let enc_opts = EncodeOptions::default();
    let dec_opts = DecodeOptions::keep_specials();

    if only_dump {
        fs::create_dir_all(&truth_dir).unwrap();
        let edge_raw = fs::read_to_string(format!("{data_dir}/corpus/edge_cases.json")).unwrap();
        let edges: Vec<String> = serde_json::from_str(&edge_raw).unwrap();
        let mut edge_truth: Vec<Vec<u32>> = Vec::with_capacity(edges.len());
        for s in &edges {
            let hf_ids = hf.encode(s.as_str(), &enc_opts).wait().unwrap()[0]
                .ids()
                .to_vec();
            edge_truth.push(hf_ids);
        }
        fs::write(
            format!("{truth_dir}/edge_cases_truth.json"),
            serde_json::to_string(&edge_truth).unwrap(),
        )
        .unwrap();
        for name in ["short_prompt", "medium_code", "long_context", "multilingual"] {
            let text = fs::read_to_string(format!("{data_dir}/corpus/{name}.txt")).unwrap();
            let hf_ids = hf.encode(text.as_str(), &enc_opts).wait().unwrap()[0]
                .ids()
                .to_vec();
            write_u32_le(&format!("{truth_dir}/{name}.u32"), &hf_ids);
            if name == "long_context" {
                let hf_dec = hf.decode(&hf_ids, &dec_opts).unwrap();
                fs::write(format!("{truth_dir}/decode_long.txt"), hf_dec).unwrap();
            }
        }
        println!("Dumped HF truth for {tok_path} -> {truth_dir} (load={hf_load_ms:.1}ms)");
        return;
    }

    let t0 = Instant::now();
    let ft_opt = match fastokens::Tokenizer::from_file(Path::new(&tok_path)) {
        Ok(f) => Some(f),
        Err(e) => {
            println!("fastokens: UNSUPPORTED ({:?})", e);
            None
        }
    };
    let ft_load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if ft_opt.is_none() {
        println!("Loaded {tok_path}: hf-tokenizers={:.1}ms, fastokens=UNSUPPORTED", hf_load_ms);
        let long_text = fs::read_to_string(format!("{data_dir}/corpus/long_context.txt")).unwrap();
        let hf_ids = hf.encode(long_text.as_str(), &enc_opts).wait().unwrap()[0].ids().to_vec();
        let (hf_med, _, _) = bench_single(5, 11, 3, || {
            let e = hf.encode(long_text.as_str(), &enc_opts).wait().unwrap();
            e[0].ids().len()
        });
        let (hf_dec_med, _, _) = bench_single(10, 15, 20, || {
            let s = hf.decode(&hf_ids, &dec_opts).unwrap();
            s.len()
        });
        let hf_mbs = (long_text.len() as f64) / (hf_med * 1e-9) / 1e6;
        let hf_dec_mbs = (long_text.len() as f64) / (hf_dec_med * 1e-9) / 1e6;
        println!("long_context        {:>9} {:>8} | {:>10.1} MB/s | fastokens=UNSUPPORTED", long_text.len(), hf_ids.len(), hf_mbs);
        println!("decode_long         {:>9} {:>8} | {:>10.1} MB/s | fastokens=UNSUPPORTED", long_text.len(), hf_ids.len(), hf_dec_mbs);
        return;
    }
    let ft = ft_opt.unwrap();

    println!(
        "Loaded {tok_path}: hf-tokenizers={:.1}ms, fastokens={:.1}ms",
        hf_load_ms, ft_load_ms
    );

    let corpora = [
        ("short_prompt", format!("{data_dir}/corpus/short_prompt.txt"), 2000usize, 15usize, 1000usize),
        ("medium_code", format!("{data_dir}/corpus/medium_code.txt"), 50usize, 15usize, 20usize),
        ("long_context", format!("{data_dir}/corpus/long_context.txt"), 5usize, 11usize, 3usize),
        ("multilingual", format!("{data_dir}/corpus/multilingual.txt"), 20usize, 15usize, 10usize),
    ];

    if dump_truth {
        fs::create_dir_all(&truth_dir).unwrap();
    }

    // 1. Verify edge cases
    let edge_raw = fs::read_to_string(format!("{data_dir}/corpus/edge_cases.json")).unwrap();
    let edges: Vec<String> = serde_json::from_str(&edge_raw).unwrap();
    let mut edge_truth: Vec<Vec<u32>> = Vec::with_capacity(edges.len());
    let mut ft_edge_mismatches = 0usize;
    for (i, s) in edges.iter().enumerate() {
        let hf_ids = hf.encode(s.as_str(), &enc_opts).wait().unwrap()[0]
            .ids()
            .to_vec();
        let ft_ids = ft.encode_with_special_tokens(s.as_str(), true).unwrap();
        if hf_ids != ft_ids {
            ft_edge_mismatches += 1;
            println!(
                "  [edge mismatch #{i}] {:?}\n    hf={:?}\n    ft={:?}",
                s, hf_ids, ft_ids
            );
        }
        edge_truth.push(hf_ids);
    }
    println!(
        "Edge cases ({} total): fastokens mismatches vs hf = {}",
        edges.len(),
        ft_edge_mismatches
    );
    if dump_truth {
        fs::write(
            format!("{truth_dir}/edge_cases_truth.json"),
            serde_json::to_string(&edge_truth).unwrap(),
        )
        .unwrap();
    }

    println!();
    println!(
        "{:<16} {:>9} {:>8} | {:>14} {:>10} | {:>14} {:>10} | {:>8}",
        "Workload", "Bytes", "Tokens", "HF med (MB/s)", "HF Mtok/s", "FT med (MB/s)", "FT Mtok/s", "FT/HF"
    );
    println!("{}", "-".repeat(108));

    let mut long_ids_for_decode = Vec::new();
    let mut long_bytes = 0usize;

    for (name, path, warmup, samples, iters) in &corpora {
        let text = fs::read_to_string(path).unwrap();
        let hf_ids = hf.encode(text.as_str(), &enc_opts).wait().unwrap()[0]
            .ids()
            .to_vec();
        let ft_ids = ft.encode_with_special_tokens(text.as_str(), true).unwrap();
        if hf_ids != ft_ids {
            println!("  WARNING: {name} hf vs ft mismatch! hf_len={} ft_len={}", hf_ids.len(), ft_ids.len());
        }
        if dump_truth {
            write_u32_le(&format!("{truth_dir}/{name}.u32"), &hf_ids);
        }
        if *name == "long_context" {
            long_ids_for_decode = hf_ids.clone();
            long_bytes = text.len();
        }

        let (hf_med, _hf_p95, toks) = bench_single(*warmup, *samples, *iters, || {
            let enc = hf.encode(black_box(text.as_str()), &enc_opts).wait().unwrap();
            enc[0].ids().len()
        });
        let (ft_med, _ft_p95, _) = bench_single(*warmup, *samples, *iters, || {
            let ids = ft.encode_with_special_tokens(black_box(text.as_str()), true).unwrap();
            ids.len()
        });

        let bytes = text.len() as f64;
        let hf_mbs = bytes / (hf_med * 1e-9) / 1e6;
        let ft_mbs = bytes / (ft_med * 1e-9) / 1e6;
        let hf_mtoks = (toks as f64) / (hf_med * 1e-9) / 1e6;
        let ft_mtoks = (toks as f64) / (ft_med * 1e-9) / 1e6;

        println!(
            "{:<16} {:>9} {:>8} | {:>6.1} MB/s   {:>8.2} | {:>6.1} MB/s   {:>8.2} | {:>6.2}x",
            name,
            text.len(),
            toks,
            hf_mbs,
            hf_mtoks,
            ft_mbs,
            ft_mtoks,
            ft_mbs / hf_mbs
        );
    }

    // Batch 64 docs: 1T and MT
    let mut batch_docs = Vec::with_capacity(64);
    let mut batch_bytes = 0usize;
    for i in 0..64 {
        let s = fs::read_to_string(format!("{data_dir}/corpus/batch/doc_{i:02}.txt")).unwrap();
        batch_bytes += s.len();
        batch_docs.push(s);
    }
    let batch_refs: Vec<&str> = batch_docs.iter().map(|s| s.as_str()).collect();

    if dump_truth {
        let mut all_ids = Vec::new();
        for s in &batch_refs {
            let ids = hf.encode(*s, &enc_opts).wait().unwrap()[0].ids().to_vec();
            all_ids.extend_from_slice(&ids);
        }
        write_u32_le(&format!("{truth_dir}/batch_64.u32"), &all_ids);
    }

    // Batch 1T
    let (hf_b1_med, _, b_toks) = bench_single(5, 11, 5, || {
        let mut total = 0usize;
        for &s in &batch_refs {
            let enc = hf.encode(black_box(s), &enc_opts).wait().unwrap();
            total += enc[0].ids().len();
        }
        total
    });
    let (ft_b1_med, _, _) = bench_single(5, 11, 5, || {
        let mut total = 0usize;
        for &s in &batch_refs {
            let ids = ft.encode_with_special_tokens(black_box(s), true).unwrap();
            total += ids.len();
        }
        total
    });
    println!(
        "{:<16} {:>9} {:>8} | {:>6.1} MB/s   {:>8.2} | {:>6.1} MB/s   {:>8.2} | {:>6.2}x",
        "batch_64 (1T)",
        batch_bytes,
        b_toks,
        (batch_bytes as f64) / (hf_b1_med * 1e-9) / 1e6,
        (b_toks as f64) / (hf_b1_med * 1e-9) / 1e6,
        (batch_bytes as f64) / (ft_b1_med * 1e-9) / 1e6,
        (b_toks as f64) / (ft_b1_med * 1e-9) / 1e6,
        hf_b1_med / ft_b1_med
    );

    // Batch MT (all cores)
    let (hf_bmt_med, _, _) = bench_single(5, 11, 10, || {
        let encs = hf.encode(black_box(batch_refs.as_slice()), &enc_opts).wait().unwrap();
        encs.iter().map(|e| e.ids().len()).sum()
    });
    let (ft_bmt_med, _, _) = bench_single(5, 11, 10, || {
        let res = ft.encode_batch(black_box(&batch_refs), false).unwrap();
        res.iter().map(|v| v.len()).sum()
    });
    println!(
        "{:<16} {:>9} {:>8} | {:>6.1} MB/s   {:>8.2} | {:>6.1} MB/s   {:>8.2} | {:>6.2}x",
        "batch_64 (MT)",
        batch_bytes,
        b_toks,
        (batch_bytes as f64) / (hf_bmt_med * 1e-9) / 1e6,
        (b_toks as f64) / (hf_bmt_med * 1e-9) / 1e6,
        (batch_bytes as f64) / (ft_bmt_med * 1e-9) / 1e6,
        (b_toks as f64) / (ft_bmt_med * 1e-9) / 1e6,
        hf_bmt_med / ft_bmt_med
    );

    // Batch 1MB MT (64 x 15.7KB = ~1.01 MB)
    let med_text = fs::read_to_string(format!("{data_dir}/corpus/medium_code.txt")).unwrap();
    let batch_1m: Vec<String> = (0..64)
        .map(|i| format!("// batch_doc_{i}\n{}", med_text))
        .collect();
    let batch_1m_refs: Vec<&str> = batch_1m.iter().map(|s| s.as_str()).collect();
    let batch_1m_bytes: usize = batch_1m.iter().map(|s| s.len()).sum();

    let (hf_1m_med, _, b1m_toks) = bench_single(3, 9, 3, || {
        let encs = hf.encode(black_box(batch_1m_refs.as_slice()), &enc_opts).wait().unwrap();
        encs.iter().map(|e| e.ids().len()).sum()
    });
    let (ft_1m_med, _, _) = bench_single(3, 9, 3, || {
        let res = ft.encode_batch(black_box(&batch_1m_refs), false).unwrap();
        res.iter().map(|v| v.len()).sum()
    });
    println!(
        "{:<16} {:>9} {:>8} | {:>6.1} MB/s   {:>8.2} | {:>6.1} MB/s   {:>8.2} | {:>6.2}x",
        "batch_1mb (MT)",
        batch_1m_bytes,
        b1m_toks,
        (batch_1m_bytes as f64) / (hf_1m_med * 1e-9) / 1e6,
        (b1m_toks as f64) / (hf_1m_med * 1e-9) / 1e6,
        (batch_1m_bytes as f64) / (ft_1m_med * 1e-9) / 1e6,
        (b1m_toks as f64) / (ft_1m_med * 1e-9) / 1e6,
        hf_1m_med / ft_1m_med
    );

    // Decode long_context
    let hf_dec = hf.decode(&long_ids_for_decode, &dec_opts).unwrap();
    let ft_dec = ft.decode(&long_ids_for_decode, false).unwrap();
    assert_eq!(hf_dec, ft_dec, "decode mismatch between hf and ft");
    let (hf_dec_med, _, _) = bench_single(10, 15, 20, || {
        hf.decode(black_box(&long_ids_for_decode), &dec_opts)
            .unwrap()
            .len()
    });
    let (ft_dec_med, _, _) = bench_single(10, 15, 20, || {
        ft.decode(black_box(&long_ids_for_decode), false)
            .unwrap()
            .len()
    });
    println!(
        "{:<16} {:>9} {:>8} | {:>6.1} MB/s   {:>8.2} | {:>6.1} MB/s   {:>8.2} | {:>6.2}x",
        "decode_long",
        long_bytes,
        long_ids_for_decode.len(),
        (long_bytes as f64) / (hf_dec_med * 1e-9) / 1e6,
        (long_ids_for_decode.len() as f64) / (hf_dec_med * 1e-9) / 1e6,
        (long_bytes as f64) / (ft_dec_med * 1e-9) / 1e6,
        (long_ids_for_decode.len() as f64) / (ft_dec_med * 1e-9) / 1e6,
        hf_dec_med / ft_dec_med
    );
}
