//! Seekable Lossless Snapshot Compression, Positional-Read P99, and Frame-Level
//! Corruption Recovery Benchmark for `rag-rerank-bench` (Apache-2.0).
//!
//! Snapshot format (`.rrb` — Seekable Framed Snapshot):
//!   [Frame 0 payload][Frame 1 payload]...[Frame N-1 payload]
//!   [Seek Table: N * (offset: u64, comp_len: u32, raw_len: u32, crc32c: u32)]
//!   [Footer: magic(8) + version(u32) + frame_count(u32) + frame_size(u32) +
//!            codec_id(u32) + dict_len(u32) + seek_table_offset(u64) +
//!            dict_bytes + footer_crc32c(u32)]

use clap::Parser;
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"RRBSNAP1";
const FORMAT_VERSION: u32 = 1;
const SEEK_ENTRY_BYTES: usize = 8 + 4 + 4 + 4; // offset + comp_len + raw_len + crc32c

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Codec: raw | lz4 | snappy | zstd-1 | zstd-3 | zstd-6 | zstd-9 | zstd-dict-3 | zstd-dict-6 | all
    #[arg(long, default_value = "zstd-3")]
    codec: String,

    /// Frame size in KiB for seekable random positional reads (e.g., 64, 256, 1024)
    #[arg(long, default_value_t = 256)]
    frame_kb: usize,

    /// Number of synthetic frames when --input is omitted
    #[arg(long, default_value_t = 64)]
    frames: usize,

    /// Path to real corpus file (e.g., JSONL segments). If omitted, uses synthetic chunks.
    #[arg(long)]
    input: Option<PathBuf>,

    /// Maximum MiB to read from --input (0 = entire file)
    #[arg(long, default_value_t = 0)]
    max_mb: usize,

    /// Number of random positional frame reads to time for P50/P95/P99 latency
    #[arg(long, default_value_t = 2000)]
    random_reads: usize,

    /// Zstd dictionary size in KiB (used for zstd-dict-* codecs)
    #[arg(long, default_value_t = 112)]
    dict_kb: usize,

    /// Deterministic PRNG seed for random positional reads and fault injection
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Directory to write temporary `.rrb` snapshot files (cleaned up unless --keep-snapshots)
    #[arg(long)]
    work_dir: Option<PathBuf>,

    /// Keep generated `.rrb` snapshot files after benchmark
    #[arg(long, default_value_t = false)]
    keep_snapshots: bool,

    /// Optional JSON output path for benchmark summary/matrix
    #[arg(long)]
    output_json: Option<PathBuf>,

    /// Optional CSV output path for benchmark summary/matrix
    #[arg(long)]
    output_csv: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug)]
struct SeekEntry {
    offset: u64,
    comp_len: u32,
    raw_len: u32,
    crc32c: u32,
}

#[derive(Serialize, Debug, Clone)]
struct BenchSummary {
    codec: String,
    frame_kb: usize,
    frames: usize,
    raw_bytes: u64,
    compressed_bytes: u64,
    snapshot_file_bytes: u64,
    compression_ratio: f64,
    disk_savings_pct: f64,
    dict_bytes: usize,
    dict_train_ms: f64,
    encode_mb_s: f64,
    decode_mb_s: f64,
    random_reads: usize,
    pos_read_p50_us: f64,
    pos_read_p95_us: f64,
    pos_read_p99_us: f64,
    pos_read_max_us: f64,
    bitflip_injected: usize,
    bitflip_detected: usize,
    neighbor_frames_survived: usize,
    truncation_detected: bool,
    corrupted_frames_detected: usize,
}

/// Deterministic xorshift64* PRNG (zero external crate dependency).
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn codec_id(codec: &str) -> u32 {
    match codec {
        "raw" => 0,
        "lz4" => 1,
        "snappy" => 2,
        "zstd-1" => 3,
        "zstd-3" => 4,
        "zstd-6" => 5,
        "zstd-9" => 6,
        "zstd-dict-3" => 7,
        "zstd-dict-6" => 8,
        other => panic!("Unsupported codec: {other}"),
    }
}

/// Cross-platform positional read (`seek_read` on Windows, `read_at` on Unix).
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during positional read",
                ));
            }
            offset += n as u64;
            let tmp = buf;
            buf = &mut tmp[n..];
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during positional read",
                ));
            }
            offset += n as u64;
            let tmp = buf;
            buf = &mut tmp[n..];
        }
        Ok(())
    }
}

fn load_raw_frames(args: &Args) -> Vec<Vec<u8>> {
    let frame_bytes = args.frame_kb * 1024;
    if let Some(ref input_path) = args.input {
        let f = File::open(input_path)
            .unwrap_or_else(|e| panic!("Failed to open --input {}: {e}", input_path.display()));
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, f);
        let max_bytes: u64 = if args.max_mb > 0 {
            (args.max_mb as u64) * 1024 * 1024
        } else {
            u64::MAX
        };

        let mut frames = Vec::new();
        let mut total_read: u64 = 0;
        loop {
            if total_read >= max_bytes {
                break;
            }
            let to_read = ((max_bytes - total_read).min(frame_bytes as u64)) as usize;
            let mut buf = vec![0u8; to_read];
            let mut filled = 0usize;
            while filled < to_read {
                let n = reader.read(&mut buf[filled..]).expect("read input corpus");
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled == 0 {
                break;
            }
            buf.truncate(filled);
            total_read += filled as u64;
            frames.push(buf);
        }
        assert!(
            !frames.is_empty(),
            "Input file {} yielded 0 bytes",
            input_path.display()
        );
        frames
    } else {
        let sample_chunk = b"{\"docid\":\"msmarco_v2.1_doc_000001#0\",\"title\":\"Enterprise RAG Index Passage\",\"body\":\"Low-memory neural reranking and seekable lossless snapshot compression benchmark.\"}\n";
        let mut raw_frame = Vec::with_capacity(frame_bytes);
        while raw_frame.len() < frame_bytes {
            let take = (frame_bytes - raw_frame.len()).min(sample_chunk.len());
            raw_frame.extend_from_slice(&sample_chunk[..take]);
        }
        (0..args.frames).map(|_| raw_frame.clone()).collect()
    }
}

fn train_zstd_dict(raw_frames: &[Vec<u8>], dict_kb: usize) -> (Vec<u8>, f64) {
    let t0 = Instant::now();
    // Slice up to 1,000 fixed-size 8 KiB samples evenly across frames for dictionary training
    let sample_chunk_len = 8 * 1024;
    let mut samples: Vec<&[u8]> = Vec::with_capacity(1024);
    let step = (raw_frames.len() / 250).max(1);
    for frame in raw_frames.iter().step_by(step) {
        let mut pos = 0usize;
        while pos + 256 <= frame.len() && samples.len() < 1000 {
            let end = (pos + sample_chunk_len).min(frame.len());
            samples.push(&frame[pos..end]);
            pos = end;
        }
        if samples.len() >= 1000 {
            break;
        }
    }
    let dict = zstd::dict::from_samples(&samples, dict_kb * 1024)
        .expect("zstd dictionary training failed");
    (dict, t0.elapsed().as_secs_f64() * 1000.0)
}

fn compress_frame(
    codec: &str,
    data: &[u8],
    dict_compressor: Option<&mut zstd::bulk::Compressor<'_>>,
) -> Vec<u8> {
    match codec {
        "raw" => data.to_vec(),
        "lz4" => lz4_flex::compress_prepend_size(data),
        "snappy" => snap::raw::Encoder::new()
            .compress_vec(data)
            .expect("snappy encode"),
        "zstd-1" => zstd::bulk::compress(data, 1).expect("zstd-1 encode"),
        "zstd-3" => zstd::bulk::compress(data, 3).expect("zstd-3 encode"),
        "zstd-6" => zstd::bulk::compress(data, 6).expect("zstd-6 encode"),
        "zstd-9" => zstd::bulk::compress(data, 9).expect("zstd-9 encode"),
        "zstd-dict-3" | "zstd-dict-6" => dict_compressor
            .expect("zstd dict compressor")
            .compress(data)
            .expect("zstd-dict encode"),
        other => panic!("Unsupported codec: {other}"),
    }
}

fn decompress_frame(
    codec: &str,
    data: &[u8],
    raw_len: usize,
    dict_decompressor: Option<&mut zstd::bulk::Decompressor<'_>>,
) -> Vec<u8> {
    match codec {
        "raw" => data.to_vec(),
        "lz4" => lz4_flex::decompress_size_prepended(data).expect("lz4 decode"),
        "snappy" => snap::raw::Decoder::new()
            .decompress_vec(data)
            .expect("snappy decode"),
        "zstd-1" | "zstd-3" | "zstd-6" | "zstd-9" => {
            zstd::bulk::decompress(data, raw_len).expect("zstd decode")
        }
        "zstd-dict-3" | "zstd-dict-6" => dict_decompressor
            .expect("zstd dict decompressor")
            .decompress(data, raw_len)
            .expect("zstd-dict decode"),
        other => panic!("Unsupported codec: {other}"),
    }
}

fn write_snapshot_file(
    path: &Path,
    codec: &str,
    frame_kb: usize,
    entries: &[SeekEntry],
    payloads: &[Vec<u8>],
    dict: &[u8],
) -> u64 {
    let mut f = File::create(path).expect("create snapshot file");
    for p in payloads {
        f.write_all(p).expect("write frame payload");
    }
    let seek_table_offset = f.stream_position().expect("tell seek table offset");
    let mut table_buf = Vec::with_capacity(entries.len() * SEEK_ENTRY_BYTES);
    for e in entries {
        table_buf.extend_from_slice(&e.offset.to_le_bytes());
        table_buf.extend_from_slice(&e.comp_len.to_le_bytes());
        table_buf.extend_from_slice(&e.raw_len.to_le_bytes());
        table_buf.extend_from_slice(&e.crc32c.to_le_bytes());
    }
    f.write_all(&table_buf).expect("write seek table");
    f.write_all(dict).expect("write dict");

    // Fixed 36-byte trailer + 4-byte footer CRC32C = 40 bytes
    let mut trailer = Vec::with_capacity(40);
    trailer.extend_from_slice(MAGIC);
    trailer.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    trailer.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    trailer.extend_from_slice(&((frame_kb * 1024) as u32).to_le_bytes());
    trailer.extend_from_slice(&codec_id(codec).to_le_bytes());
    trailer.extend_from_slice(&(dict.len() as u32).to_le_bytes());
    trailer.extend_from_slice(&seek_table_offset.to_le_bytes());
    let trailer_crc = crc32c::crc32c(&trailer);
    trailer.extend_from_slice(&trailer_crc.to_le_bytes());
    f.write_all(&trailer).expect("write footer");
    f.sync_all().expect("sync snapshot file");
    f.metadata().expect("snapshot metadata").len()
}

fn validate_footer_and_load_seek_table(path: &Path) -> Result<(Vec<SeekEntry>, Vec<u8>), String> {
    let mut f = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    if file_len < 40 {
        return Err("truncated snapshot: smaller than 40-byte footer".to_string());
    }
    let mut trailer = [0u8; 40];
    read_exact_at(&f, file_len - 40, &mut trailer)
        .map_err(|e| format!("footer read failed: {e}"))?;

    if &trailer[0..8] != MAGIC {
        return Err("corrupted/truncated snapshot: invalid magic".to_string());
    }
    let expected_crc = u32::from_le_bytes(trailer[36..40].try_into().unwrap());
    let actual_crc = crc32c::crc32c(&trailer[0..36]);
    if actual_crc != expected_crc {
        return Err("corrupted footer: CRC32C mismatch".to_string());
    }
    let frame_count = u32::from_le_bytes(trailer[12..16].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(trailer[24..28].try_into().unwrap()) as usize;
    let seek_offset = u64::from_le_bytes(trailer[28..36].try_into().unwrap());
    let table_bytes = (frame_count * SEEK_ENTRY_BYTES) as u64;
    if seek_offset + table_bytes + (dict_len as u64) + 40 != file_len {
        return Err("truncated snapshot: seek table / dict bounds mismatch".to_string());
    }

    let mut raw_table = vec![0u8; table_bytes as usize];
    read_exact_at(&f, seek_offset, &mut raw_table)
        .map_err(|e| format!("seek table read failed: {e}"))?;
    let mut entries = Vec::with_capacity(frame_count);
    for chunk in raw_table.chunks_exact(SEEK_ENTRY_BYTES) {
        entries.push(SeekEntry {
            offset: u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
            comp_len: u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
            raw_len: u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
            crc32c: u32::from_le_bytes(chunk[16..20].try_into().unwrap()),
        });
    }

    let mut dict = vec![0u8; dict_len];
    if dict_len > 0 {
        f.seek(SeekFrom::Start(seek_offset + table_bytes))
            .map_err(|e| format!("seek dict failed: {e}"))?;
        f.read_exact(&mut dict)
            .map_err(|e| format!("read dict failed: {e}"))?;
    }
    Ok((entries, dict))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_single_codec(
    codec: &str,
    raw_frames: &[Vec<u8>],
    args: &Args,
    work_dir: &Path,
) -> BenchSummary {
    let raw_bytes: u64 = raw_frames.iter().map(|f| f.len() as u64).sum();

    let (dict, dict_train_ms) = if codec.starts_with("zstd-dict-") {
        train_zstd_dict(raw_frames, args.dict_kb)
    } else {
        (Vec::new(), 0.0)
    };

    let mut dict_comp = match codec {
        "zstd-dict-3" => Some(zstd::bulk::Compressor::with_dictionary(3, &dict).unwrap()),
        "zstd-dict-6" => Some(zstd::bulk::Compressor::with_dictionary(6, &dict).unwrap()),
        _ => None,
    };

    // 1. Encode all frames + compute per-frame CRC32C
    let t0 = Instant::now();
    let mut payloads = Vec::with_capacity(raw_frames.len());
    let mut entries = Vec::with_capacity(raw_frames.len());
    let mut offset = 0u64;
    for raw in raw_frames {
        let comp = compress_frame(codec, raw, dict_comp.as_mut());
        let crc = crc32c::crc32c(&comp);
        entries.push(SeekEntry {
            offset,
            comp_len: comp.len() as u32,
            raw_len: raw.len() as u32,
            crc32c: crc,
        });
        offset += comp.len() as u64;
        payloads.push(comp);
    }
    let encode_s = t0.elapsed().as_secs_f64().max(1e-9);
    let compressed_bytes = offset;

    // 2. Write seekable `.rrb` snapshot to disk
    let snap_path = work_dir.join(format!("snapshot_{codec}_{}kb.rrb", args.frame_kb));
    let snapshot_file_bytes =
        write_snapshot_file(&snap_path, codec, args.frame_kb, &entries, &payloads, &dict);

    // 3. Reload footer + seek table from disk & run full sequential decode verification
    let (disk_entries, disk_dict) =
        validate_footer_and_load_seek_table(&snap_path).expect("valid snapshot footer");
    assert_eq!(disk_entries.len(), raw_frames.len());

    let mut dict_decomp = if codec.starts_with("zstd-dict-") {
        Some(zstd::bulk::Decompressor::with_dictionary(&disk_dict).unwrap())
    } else {
        None
    };

    let reader = File::open(&snap_path).expect("open snapshot for decode");
    let t1 = Instant::now();
    let mut read_buf = Vec::new();
    for (idx, entry) in disk_entries.iter().enumerate() {
        read_buf.resize(entry.comp_len as usize, 0);
        read_exact_at(&reader, entry.offset, &mut read_buf).expect("read frame");
        assert_eq!(
            crc32c::crc32c(&read_buf),
            entry.crc32c,
            "CRC32C mismatch on frame {idx}"
        );
        let restored = decompress_frame(
            codec,
            &read_buf,
            entry.raw_len as usize,
            dict_decomp.as_mut(),
        );
        assert_eq!(restored.len(), entry.raw_len as usize);
        if idx == 0 || idx == raw_frames.len() - 1 {
            assert_eq!(restored, raw_frames[idx], "Lossless byte verification failed");
        }
    }
    let decode_s = t1.elapsed().as_secs_f64().max(1e-9);

    // 4. Random positional read latency benchmark (P50 / P95 / P99 / Max in microseconds)
    let mut rng = XorShift64::new(args.seed);
    let mut latencies_us = Vec::with_capacity(args.random_reads);
    for _ in 0..args.random_reads {
        let idx = rng.next_usize(disk_entries.len());
        let entry = disk_entries[idx];
        let tr = Instant::now();
        read_buf.resize(entry.comp_len as usize, 0);
        read_exact_at(&reader, entry.offset, &mut read_buf).expect("positional read");
        assert_eq!(crc32c::crc32c(&read_buf), entry.crc32c);
        let restored = decompress_frame(
            codec,
            &read_buf,
            entry.raw_len as usize,
            dict_decomp.as_mut(),
        );
        std::hint::black_box(&restored);
        latencies_us.push(tr.elapsed().as_secs_f64() * 1_000_000.0);
    }
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    drop(reader);

    // 5. Fault-injection test A: On-disk 1-bit flip in 8 distinct frames + neighbor survival check
    let fault_path = work_dir.join(format!("fault_{codec}_{}kb.rrb", args.frame_kb));
    fs::copy(&snap_path, &fault_path).expect("copy snapshot for fault injection");
    let bitflip_count = 8usize.min(disk_entries.len());
    let mut injected_indices = Vec::with_capacity(bitflip_count);
    let step = (disk_entries.len() / bitflip_count).max(1);
    for i in 0..bitflip_count {
        injected_indices.push((i * step).min(disk_entries.len() - 1));
    }
    injected_indices.sort_unstable();
    injected_indices.dedup();

    {
        let mut wf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&fault_path)
            .expect("open fault copy");
        for &idx in &injected_indices {
            let entry = disk_entries[idx];
            if entry.comp_len == 0 {
                continue;
            }
            let target_off = entry.offset + (entry.comp_len as u64 / 2);
            let mut b = [0u8; 1];
            wf.seek(SeekFrom::Start(target_off)).unwrap();
            wf.read_exact(&mut b).unwrap();
            b[0] ^= 0x01;
            wf.seek(SeekFrom::Start(target_off)).unwrap();
            wf.write_all(&b).unwrap();
        }
        wf.sync_all().unwrap();
    }

    let fault_reader = File::open(&fault_path).expect("open fault snapshot");
    let mut bitflip_detected = 0usize;
    let mut neighbor_survived = 0usize;
    for &idx in &injected_indices {
        let entry = disk_entries[idx];
        read_buf.resize(entry.comp_len as usize, 0);
        read_exact_at(&fault_reader, entry.offset, &mut read_buf).unwrap();
        if crc32c::crc32c(&read_buf) != entry.crc32c {
            bitflip_detected += 1;
        }
        // Check immediate neighbor frame remains lossless and readable
        let neighbor = if idx + 1 < disk_entries.len() {
            idx + 1
        } else {
            idx.saturating_sub(1)
        };
        if !injected_indices.contains(&neighbor) {
            let ne = disk_entries[neighbor];
            read_buf.resize(ne.comp_len as usize, 0);
            read_exact_at(&fault_reader, ne.offset, &mut read_buf).unwrap();
            if crc32c::crc32c(&read_buf) == ne.crc32c {
                let restored = decompress_frame(
                    codec,
                    &read_buf,
                    ne.raw_len as usize,
                    dict_decomp.as_mut(),
                );
                if restored == raw_frames[neighbor] {
                    neighbor_survived += 1;
                }
            }
        }
    }
    drop(fault_reader);

    // 6. Fault-injection test B: Truncated file detection
    {
        let tf = OpenOptions::new().write(true).open(&fault_path).unwrap();
        tf.set_len(snapshot_file_bytes.saturating_sub(17)).unwrap();
    }
    let truncation_detected = validate_footer_and_load_seek_table(&fault_path).is_err();
    let _ = fs::remove_file(&fault_path);
    if !args.keep_snapshots {
        let _ = fs::remove_file(&snap_path);
    }

    let compression_ratio = raw_bytes as f64 / compressed_bytes.max(1) as f64;
    let disk_savings_pct = (1.0 - (snapshot_file_bytes as f64 / raw_bytes.max(1) as f64)) * 100.0;

    BenchSummary {
        codec: codec.to_string(),
        frame_kb: args.frame_kb,
        frames: raw_frames.len(),
        raw_bytes,
        compressed_bytes,
        snapshot_file_bytes,
        compression_ratio,
        disk_savings_pct,
        dict_bytes: dict.len(),
        dict_train_ms,
        encode_mb_s: (raw_bytes as f64 / (1024.0 * 1024.0)) / encode_s,
        decode_mb_s: (raw_bytes as f64 / (1024.0 * 1024.0)) / decode_s,
        random_reads: args.random_reads,
        pos_read_p50_us: percentile(&latencies_us, 50.0),
        pos_read_p95_us: percentile(&latencies_us, 95.0),
        pos_read_p99_us: percentile(&latencies_us, 99.0),
        pos_read_max_us: *latencies_us.last().unwrap_or(&0.0),
        bitflip_injected: injected_indices.len(),
        bitflip_detected,
        neighbor_frames_survived: neighbor_survived,
        truncation_detected,
        corrupted_frames_detected: bitflip_detected,
    }
}

fn write_csv(path: &Path, rows: &[BenchSummary]) {
    let mut out = String::from(
        "codec,frame_kb,frames,raw_bytes,compressed_bytes,snapshot_file_bytes,compression_ratio,disk_savings_pct,dict_bytes,dict_train_ms,encode_mb_s,decode_mb_s,random_reads,pos_read_p50_us,pos_read_p95_us,pos_read_p99_us,pos_read_max_us,bitflip_injected,bitflip_detected,neighbor_frames_survived,truncation_detected\n",
    );
    for r in rows {
        out.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{:.2},{},{:.2},{:.2},{:.2},{},{:.2},{:.2},{:.2},{:.2},{},{},{},{}\n",
            r.codec,
            r.frame_kb,
            r.frames,
            r.raw_bytes,
            r.compressed_bytes,
            r.snapshot_file_bytes,
            r.compression_ratio,
            r.disk_savings_pct,
            r.dict_bytes,
            r.dict_train_ms,
            r.encode_mb_s,
            r.decode_mb_s,
            r.random_reads,
            r.pos_read_p50_us,
            r.pos_read_p95_us,
            r.pos_read_p99_us,
            r.pos_read_max_us,
            r.bitflip_injected,
            r.bitflip_detected,
            r.neighbor_frames_survived,
            r.truncation_detected
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, out).expect("write csv");
}

fn main() {
    let args = Args::parse();
    let raw_frames = load_raw_frames(&args);

    let work_dir = args
        .work_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("rag_rerank_bench_snapshots"));
    fs::create_dir_all(&work_dir).expect("create work_dir");

    let codecs: Vec<&str> = if args.codec == "all" {
        vec![
            "raw",
            "lz4",
            "snappy",
            "zstd-1",
            "zstd-3",
            "zstd-6",
            "zstd-9",
            "zstd-dict-3",
            "zstd-dict-6",
        ]
    } else {
        vec![args.codec.as_str()]
    };

    let mut results = Vec::with_capacity(codecs.len());
    for codec in codecs {
        let summary = run_single_codec(codec, &raw_frames, &args, &work_dir);
        results.push(summary);
    }

    if let Some(ref json_path) = args.output_json {
        if let Some(parent) = json_path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let body = if results.len() == 1 {
            serde_json::to_string_pretty(&results[0]).unwrap()
        } else {
            serde_json::to_string_pretty(&results).unwrap()
        };
        fs::write(json_path, body).expect("write output_json");
    }
    if let Some(ref csv_path) = args.output_csv {
        write_csv(csv_path, &results);
    }

    if results.len() == 1 {
        println!("{}", serde_json::to_string_pretty(&results[0]).unwrap());
    } else {
        println!("{}", serde_json::to_string_pretty(&results).unwrap());
    }
}
