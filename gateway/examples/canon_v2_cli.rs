// SPDX-License-Identifier: Apache-2.0
// Lightweight CLI helper for automated Rust <-> C++ differential fuzzing of
// `utf8_canon_sha256_b256_v2` prefix hashing.
// Reads JSONL OpenAI request objects from stdin (or a file path arg) and emits
// one JSON summary line per request with `seed`, `block_count`, `blocks`, and `tail_markers`.

use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

use g2m_gateway::prefix_index::{compute_canon_prefix_summary_v2, extract_request_features};
use serde_json::{json, Value};

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let reader: Box<dyn BufRead> = if args.len() > 1 && args[1] != "-" {
        Box::new(BufReader::new(File::open(&args[1])?))
    } else {
        Box::new(BufReader::new(io::stdin().lock()))
    };
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let body: Value = serde_json::from_str(trimmed).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {}: invalid JSON: {e}", line_no + 1),
            )
        })?;
        let feat = extract_request_features(&body);
        let summary = compute_canon_prefix_summary_v2(&feat);
        let blocks: Vec<String> = summary.blocks.iter().map(|k| format!("{k:032x}")).collect();
        let rec = json!({
            "seed": format!("{:032x}", summary.seed),
            "block_count": blocks.len(),
            "blocks": blocks,
            "tail_markers": summary.tail_markers,
        });
        serde_json::to_writer(&mut out, &rec)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}
