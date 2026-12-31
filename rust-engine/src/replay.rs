//! Write training examples in the exact Python replay format
//! (`azchess.replay.ReplayBuffer.save`): a .npz with fields
//!   planes_u8 (N,20,8,8) uint8   (planes quantized x100, exact)
//!   offsets (N+1,) int64
//!   policy_indices (total,) int64
//!   policy_probabilities (total,) float32
//!   players (N,) bool            (True = White)
//!   results (N,) float32
//!   policy_weights/value_weights/root_qs (N,) float32 (fixed-v4)
//!   root_q_valid (N,) bool
//!   capacity (1,) int64
//! so `ReplayBuffer.load(path)` in Python reads Rust self-play output
//! unchanged. The .npz is an uncompressed (stored) zip of .npy entries;
//! numpy reads stored and deflated npz identically. Written by hand to
//! avoid extra crates.

use std::io::Write;
use std::path::Path;

use shakmaty::Color;

use crate::selfplay::TrainingExample;
use crate::INPUT_PLANES;

pub fn write_replay_npz(
    path: impl AsRef<Path>,
    examples: &[TrainingExample],
    capacity: i64,
) -> std::io::Result<()> {
    let n = examples.len();
    let mut planes_u8 = Vec::with_capacity(n * INPUT_PLANES * 64);
    for ex in examples {
        for v in ex.planes {
            // Python: np.rint(planes * 100).astype(uint8); values are
            // 0/1 plus halfmove/100, so this is exact.
            planes_u8.push((v * 100.0).round() as u8);
        }
    }
    let mut offsets: Vec<i64> = Vec::with_capacity(n + 1);
    offsets.push(0);
    for ex in examples {
        offsets.push(offsets.last().unwrap() + ex.policy_indices.len() as i64);
    }
    let indices: Vec<i64> = examples
        .iter()
        .flat_map(|e| e.policy_indices.iter().copied())
        .collect();
    let probs: Vec<f32> = examples
        .iter()
        .flat_map(|e| e.policy_probabilities.iter().copied())
        .collect();
    let players: Vec<u8> = examples
        .iter()
        .map(|e| (e.player == Color::White) as u8)
        .collect();
    let results: Vec<f32> = examples.iter().map(|e| e.result).collect();
    let policy_weights: Vec<f32> = examples.iter().map(|e| e.policy_weight).collect();
    let value_weights: Vec<f32> = examples.iter().map(|e| e.value_weight).collect();
    let root_qs: Vec<f32> = examples.iter().map(|e| e.root_q).collect();
    let root_q_valid: Vec<u8> = examples.iter().map(|e| e.root_q_valid as u8).collect();

    let entries: Vec<(&str, Vec<u8>)> = vec![
        ("planes_u8.npy", npy("<u1", &[n, INPUT_PLANES, 8, 8], &planes_u8)),
        ("offsets.npy", npy("<i8", &[n + 1], &i64_bytes(&offsets))),
        (
            "policy_indices.npy",
            npy("<i8", &[indices.len()], &i64_bytes(&indices)),
        ),
        (
            "policy_probabilities.npy",
            npy("<f4", &[probs.len()], &f32_bytes(&probs)),
        ),
        ("players.npy", npy("|b1", &[n], &players)),
        ("results.npy", npy("<f4", &[n], &f32_bytes(&results))),
        (
            "policy_weights.npy",
            npy("<f4", &[n], &f32_bytes(&policy_weights)),
        ),
        (
            "value_weights.npy",
            npy("<f4", &[n], &f32_bytes(&value_weights)),
        ),
        ("root_qs.npy", npy("<f4", &[n], &f32_bytes(&root_qs))),
        ("root_q_valid.npy", npy("|b1", &[n], &root_q_valid)),
        ("capacity.npy", npy("<i8", &[1], &i64_bytes(&[capacity]))),
    ];

    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in &entries {
        let offset = out.len() as u32;
        let crc = crc32(data);
        // Local file header (stored, no compression).
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x21u16.to_le_bytes()); // mod date (1980-01-01)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        // Central directory entry.
        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x21u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let central_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x06054b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    let mut file = std::fs::File::create(path)?;
    file.write_all(&out)
}

fn npy(descr: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    // Header padded so magic+version+len+header is a multiple of 64.
    let mut header = dict.into_bytes();
    let total_without_pad = 10 + header.len() + 1; // + newline
    let pad = (64 - total_without_pad % 64) % 64;
    header.extend(std::iter::repeat_n(b' ', pad));
    header.push(b'\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(data);
    out
}

fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn npz_structure() {
        let examples = vec![TrainingExample {
            planes: [0.0; INPUT_PLANES * 64],
            policy_indices: vec![10, 20],
            policy_probabilities: vec![0.25, 0.75],
            player: Color::White,
            result: 1.0,
            policy_weight: 0.0,
            value_weight: 1.0,
            root_q: -0.25,
            root_q_valid: true,
        }];
        let path = std::env::temp_dir().join("rust_engine_replay_test.npz");
        write_replay_npz(&path, &examples, 500_000).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        // Zip local header + npy magic present; full validation is done
        // by loading with Python ReplayBuffer.load (scripts check).
        assert_eq!(&bytes[0..4], &0x04034b50u32.to_le_bytes());
        assert!(bytes.windows(6).any(|w| w == b"\x93NUMPY"));
        std::fs::remove_file(&path).ok();
    }
}
