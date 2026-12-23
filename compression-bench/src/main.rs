//! Seekable Lossless Snapshot Compression & Frame-Level Corruption Recovery Benchmark.
//! Reference benchmark module for `rag-rerank-bench` (Apache-2.0).

use clap::Parser;
use serde::Serialize;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Codec: raw | lz4 | snappy | zstd-1 | zstd-3 | zstd-6 | zstd-9
    #[arg(long, default_value = "zstd-3")]
    codec: String,

    /// Frame size in KiB for seekable random positional reads
    #[arg(long, default_value_t = 256)]
    frame_kb: usize,

    /// Number of synthetic or corpus frames to benchmark
    #[arg(long, default_value_t = 64)]
    frames: usize,
}

#[derive(Serialize)]
struct BenchSummary {
    codec: String,
    frame_kb: usize,
    raw_bytes: usize,
    compressed_bytes: usize,
    compression_ratio: f64,
    encode_mb_s: f64,
    decode_mb_s: f64,
    corrupted_frames_detected: usize,
}

fn compress_frame(codec: &str, data: &[u8]) -> Vec<u8> {
    match codec {
        "raw" => data.to_vec(),
        "lz4" => lz4_flex::compress_prepend_size(data),
        "snappy" => snap::raw::Encoder::new().compress_vec(data).expect("snappy encode"),
        "zstd-1" => zstd::bulk::compress(data, 1).expect("zstd-1 encode"),
        "zstd-3" => zstd::bulk::compress(data, 3).expect("zstd-3 encode"),
        "zstd-6" => zstd::bulk::compress(data, 6).expect("zstd-6 encode"),
        "zstd-9" => zstd::bulk::compress(data, 9).expect("zstd-9 encode"),
        other => panic!("Unsupported codec: {other}"),
    }
}

fn decompress_frame(codec: &str, data: &[u8], raw_len: usize) -> Vec<u8> {
    match codec {
        "raw" => data.to_vec(),
        "lz4" => lz4_flex::decompress_size_prepended(data).expect("lz4 decode"),
        "snappy" => snap::raw::Decoder::new().decompress_vec(data).expect("snappy decode"),
        c if c.starts_with("zstd-") => zstd::bulk::decompress(data, raw_len).expect("zstd decode"),
        other => panic!("Unsupported codec: {other}"),
    }
}

fn main() {
    let args = Args::parse();
    let frame_bytes = args.frame_kb * 1024;
    let sample_chunk = b"{\"docid\":\"msmarco_v2.1_doc_000001#0\",\"title\":\"Enterprise RAG Index Passage\",\"body\":\"Low-memory neural reranking and seekable lossless snapshot compression benchmark.\"}\n";
    let mut raw_frame = Vec::with_capacity(frame_bytes);
    while raw_frame.len() < frame_bytes {
        let take = (frame_bytes - raw_frame.len()).min(sample_chunk.len());
        raw_frame.extend_from_slice(&sample_chunk[..take]);
    }

    let t0 = Instant::now();
    let mut frames_out = Vec::with_capacity(args.frames);
    let mut checksums = Vec::with_capacity(args.frames);
    for _ in 0..args.frames {
        let c = compress_frame(&args.codec, &raw_frame);
        checksums.push(crc32c::crc32c(&c));
        frames_out.push(c);
    }
    let encode_s = t0.elapsed().as_secs_f64().max(1e-9);

    let compressed_bytes: usize = frames_out.iter().map(|f| f.len()).sum();
    let raw_bytes = frame_bytes * args.frames;

    // Fault-injection check: flip 1 bit in frame 0 and confirm CRC32C detection
    let mut corrupted_detected = 0usize;
    if let Some(first) = frames_out.first_mut() {
        let mut tampered = first.clone();
        tampered[0] ^= 0x01;
        if crc32c::crc32c(&tampered) != checksums[0] {
            corrupted_detected += 1;
        }
    }

    let t1 = Instant::now();
    for (frame, expected_crc) in frames_out.iter().zip(checksums.iter()) {
        assert_eq!(crc32c::crc32c(frame), *expected_crc, "CRC32C mismatch");
        let restored = decompress_frame(&args.codec, frame, frame_bytes);
        assert_eq!(restored.len(), frame_bytes);
    }
    let decode_s = t1.elapsed().as_secs_f64().max(1e-9);

    let summary = BenchSummary {
        codec: args.codec,
        frame_kb: args.frame_kb,
        raw_bytes,
        compressed_bytes,
        compression_ratio: raw_bytes as f64 / compressed_bytes.max(1) as f64,
        encode_mb_s: (raw_bytes as f64 / (1024.0 * 1024.0)) / encode_s,
        decode_mb_s: (raw_bytes as f64 / (1024.0 * 1024.0)) / decode_s,
        corrupted_frames_detected: corrupted_detected,
    };
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
}
