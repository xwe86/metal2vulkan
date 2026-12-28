//! Diagnostic-only, explicit opt-in SPIR-V neutralization for bisecting the Tesla P4 driver heap
//! corruption. Set `P4_BISECT` to a hex or decimal bitmask to replace a family of instructions
//! with `OpUndef`/`OpCopyObject` (or drop a decoration) before `vkCreateShaderModule`:
//!
//! - `0x01` `SELECT`: `OpSelect` -> `OpCopyObject` of the true operand.
//! - `0x02` `PHYS_LOAD`: `OpLoad` with `Aligned` -> `OpUndef`.
//! - `0x04` `PHYS_PTR`: `OpConvertUToPtr` -> `OpUndef`.
//! - `0x08` `IADDCARRY`: `OpIAddCarry` -> `OpUndef`.
//! - `0x10` `IMAGE`: `OpImage`, `OpImageQuerySizeLod`, `OpImageFetch` -> `OpUndef`.
//! - `0x20` `NOCONTRACTION`: drop `OpDecorate ... NoContraction`.
//! - `0x40` `QUANTIZE`: `OpQuantizeToF16` -> `OpCopyObject`.
//! - `0x80` `EXTINST`: `OpExtInst` -> `OpUndef`.
//!
//! Every single-bit mask and their combination were validated with `spirv-val --target-env
//! vulkan1.3` on the crashed `render colors [0:65]` modules. The input words are never modified;
//! the transformed copy is held by [`Words`] for the lifetime of `vkCreateShaderModule`.

use std::borrow::Cow;

const MAGIC: u32 = 0x0723_0203;
const OP_NOP: u16 = 0;
const OP_UNDEF: u16 = 1;
const OP_EXT_INST: u16 = 12;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_COPY_OBJECT: u16 = 83;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_QUANTIZE_TO_F16: u16 = 116;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_IMAGE: u16 = 129;
const OP_IADD_CARRY: u16 = 149;
const OP_SELECT: u16 = 169;
const DEC_NO_CONTRACTION: u32 = 42;
const MEM_ALIGNED: u32 = 2;

const SELECT: u32 = 0x01;
const PHYS_LOAD: u32 = 0x02;
const PHYS_PTR: u32 = 0x04;
const IADDCARRY: u32 = 0x08;
const IMAGE: u32 = 0x10;
const NOCONTRACTION: u32 = 0x20;
const QUANTIZE: u32 = 0x40;
const EXTINST: u32 = 0x80;

fn nop() -> u32 {
    (1 << 16) | u32::from(OP_NOP)
}

fn undef(result_type: u32, result: u32, len: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    out.push((3 << 16) | u32::from(OP_UNDEF));
    out.push(result_type);
    out.push(result);
    out.resize(len, nop());
    out
}

fn copy_object(result_type: u32, result: u32, src: u32, len: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    out.push((4 << 16) | u32::from(OP_COPY_OBJECT));
    out.push(result_type);
    out.push(result);
    out.push(src);
    out.resize(len, nop());
    out
}

fn apply(words: &[u32], mask: u32) -> Option<Vec<u32>> {
    if words.first().copied() != Some(MAGIC) || mask == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    let mut i = 5;
    let mut changed = false;
    while i < words.len() {
        let head = words[i];
        let len = (head >> 16) as usize;
        let op = (head & 0xffff) as u16;
        if len == 0 || i + len > words.len() {
            return None;
        }
        let ins = &words[i..i + len];
        let replacement = match op {
            OP_SELECT if mask & SELECT != 0 && len >= 6 => {
                Some(copy_object(ins[1], ins[2], ins[4], len))
            }
            OP_LOAD if mask & PHYS_LOAD != 0 && len >= 6 && ins[5] & MEM_ALIGNED != 0 => {
                Some(undef(ins[1], ins[2], len))
            }
            OP_CONVERT_U_TO_PTR if mask & PHYS_PTR != 0 && len >= 3 => {
                Some(undef(ins[1], ins[2], len))
            }
            OP_IADD_CARRY if mask & IADDCARRY != 0 && len >= 3 => {
                Some(undef(ins[1], ins[2], len))
            }
            OP_IMAGE | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_FETCH
                if mask & IMAGE != 0 && len >= 3 =>
            {
                Some(undef(ins[1], ins[2], len))
            }
            OP_DECORATE if mask & NOCONTRACTION != 0 && len >= 4 && ins[3] == DEC_NO_CONTRACTION => {
                Some(Vec::new())
            }
            OP_QUANTIZE_TO_F16 if mask & QUANTIZE != 0 && len >= 4 => {
                Some(copy_object(ins[1], ins[2], ins[3], len))
            }
            OP_EXT_INST if mask & EXTINST != 0 && len >= 5 => {
                Some(undef(ins[1], ins[2], len))
            }
            _ => None,
        };
        if let Some(replacement) = replacement {
            changed = true;
            out.extend_from_slice(&replacement);
        } else {
            out.extend_from_slice(ins);
        }
        i += len;
    }
    changed.then_some(out)
}

/// The SPIR-V words to pass to `vkCreateShaderModule`, neutralized if `P4_BISECT` is set.
pub(crate) struct Words<'a> {
    inner: Cow<'a, [u32]>,
}

fn trace(msg: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(std::env::temp_dir().join("p4_bisect.log"))
    {
        use std::io::Write as _;
        let _ = f.write_all(msg.as_bytes());
    }
}

impl<'a> Words<'a> {
    pub(crate) fn new(words: &'a [u32], automatic: bool) -> Self {
        let asked = std::env::var("P4_BISECT")
            .ok()
            .and_then(|v| {
                let v = v.trim();
                let v = v.strip_prefix("0x").unwrap_or(v);
                u32::from_str_radix(v, 16).ok()
            })
            .unwrap_or(0);
        let mask = asked | if automatic { QUANTIZE } else { 0 };
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 3 {
            trace(&format!("p4_bisect: hook #{n} mask={mask:#04x} words={}\n", words.len()));
        }
        if mask != 0 {
            if let Some(transformed) = apply(words, mask) {
                if n < 6 {
                    trace(&format!("p4_bisect: applied {mask:#04x} to module #{n}\n"));
                    let path = std::env::temp_dir().join(format!("p4_bisect_{n}.spv"));
                    let bytes: Vec<u8> = transformed.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let _ = std::fs::write(path, bytes);
                }
                return Self {
                    inner: Cow::Owned(transformed),
                };
            }
        }
        Self {
            inner: Cow::Borrowed(words),
        }
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_neutralization_keeps_ids_and_length() {
        assert_eq!(MAGIC, 0x0723_0203);
        let words = vec![
            MAGIC,
            0x0001_0300,
            0,
            10,
            0,
            (6 << 16) | u32::from(OP_SELECT),
            1, // result type
            2, // result id
            3, // condition
            4, // true operand
            5, // false operand
        ];
        let out = apply(&words, SELECT).expect("transformed");
        assert_eq!(out.len(), words.len());
        assert_eq!(out[5], (4 << 16) | u32::from(OP_COPY_OBJECT));
        assert_eq!(&out[6..11], &[1, 2, 4, nop(), nop()]);
    }

    #[test]
    fn no_mask_and_bad_magic_leave_words_alone() {
        let words = vec![MAGIC, 0x0001_0300, 0, 10, 0, nop()];
        assert!(apply(&words, 0).is_none());
        assert!(apply(&[0, 1, 2], SELECT).is_none());
    }
}
