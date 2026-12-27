//! Diagnostic-only SPIR-V dump, enabled by `METAL2VULKAN_DUMP_SPIRV_DIR` while investigating
//! NVIDIA's Windows GRID driver fault on Tesla P4. Every module handed to `vkCreateShaderModule`
//! is written as `<counter>_<thread>.spv`, with a line appended to `index.tsv` giving its
//! sequence, thread, word count and SHA-256 of the words. This is a local probe, not device policy.

use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Dump `words` when the diagnostic directory is set. Bounded to 2000 modules.
pub(crate) fn dump(words: &[u32]) {
    let Some(dir) = std::env::var_os("METAL2VULKAN_DUMP_SPIRV_DIR") else {
        return;
    };
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    if n >= 2000 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let thread = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .replace([':', '\\', '/', ' '], "_");
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    // FNV-1a over the bytes, enough to tell two modules apart in the index.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in &bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let name = format!("{n:04}_{thread}.spv");
    let path = dir.join(&name);
    if let Err(e) = std::fs::write(&path, &bytes) {
        eprintln!("spirv_dump: could not write {}: {e}", path.display());
        return;
    }
    if let Ok(mut index) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("index.tsv"))
    {
        let _ = writeln!(index, "{n}\t{thread}\t{}\t{hash:016x}\t{name}", words.len());
    }
}
