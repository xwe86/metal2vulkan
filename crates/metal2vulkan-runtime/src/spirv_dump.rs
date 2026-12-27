//! Diagnostic-only SPIR-V and pipeline-state dump, enabled by `METAL2VULKAN_DUMP_SPIRV_DIR` while
//! investigating NVIDIA's Windows GRID driver fault on Tesla P4. Every module handed to
//! `vkCreateShaderModule` is written as `<counter>_<thread>.spv`, with a line appended to
//! `index.tsv`; every `VkGraphicsPipelineCreateInfo` gets a line in `pipelines.tsv`.
//! This is a local probe, not device policy.

use ash::vk::{self, Handle};
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
static NEXT_P: AtomicU64 = AtomicU64::new(0);

fn thread_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .replace([':', '\\', '/', ' '], "_")
}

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
    let thread = thread_name();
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

/// Dump the graphics pipeline's state alongside the modules, one line per pipeline in
/// `pipelines.tsv`, so a failing pipeline's state can be compared with the ones that compiled.
pub(crate) fn pipeline(info: &vk::GraphicsPipelineCreateInfo) {
    let Some(dir) = std::env::var_os("METAL2VULKAN_DUMP_SPIRV_DIR") else {
        return;
    };
    let n = NEXT_P.fetch_add(1, Ordering::Relaxed);
    if n >= 2000 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let thread = thread_name();
    // SAFETY: these pointers are the create info's own slices, alive for this call.
    let stages = unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) };
    let stages: Vec<String> = stages
        .iter()
        .map(|s| format!("{:#x}/{}", s.stage.as_raw(), s.module.as_raw()))
        .collect();
    let colors: Vec<String> = unsafe {
        info.p_color_blend_state
            .as_ref()
            .map(|b| {
                std::slice::from_raw_parts(b.p_attachments, b.attachment_count as usize)
                    .iter()
                    .map(|a| {
                        format!(
                            "blend={} src={:#x} dst={:#x}",
                            a.blend_enable,
                            a.src_color_blend_factor.as_raw(),
                            a.dst_color_blend_factor.as_raw()
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let depth = unsafe {
        info.p_depth_stencil_state
            .as_ref()
            .map(|d| {
                format!(
                    "test={} write={} cmp={:#x}",
                    d.depth_test_enable,
                    d.depth_write_enable,
                    d.depth_compare_op.as_raw()
                )
            })
            .unwrap_or_default()
    };
    let dynamics: Vec<u32> = unsafe {
        info.p_dynamic_state
            .as_ref()
            .map(|d| {
                std::slice::from_raw_parts(d.p_dynamic_states, d.dynamic_state_count as usize)
                    .iter()
                    .map(|s| s.as_raw() as u32)
                    .collect()
            })
            .unwrap_or_default()
    };
    let raster = unsafe {
        info.p_rasterization_state
            .as_ref()
            .map(|r| format!("poly={:#x} cull={:#x}", r.polygon_mode.as_raw(), r.cull_mode.as_raw()))
            .unwrap_or_default()
    };
    let input = unsafe {
        info.p_vertex_input_state
            .as_ref()
            .map(|vi| {
                format!(
                    "bindings={} attrs={}",
                    vi.vertex_binding_description_count, vi.vertex_attribute_description_count
                )
            })
            .unwrap_or_default()
    };
    let line = format!(
        "{n}\t{thread}\tflags={:#x}\tstages=[{}]\tcolors=[{}]\tdepth={}\tdyn={:?}\tinput={}\traster={}\n",
        info.flags.as_raw(),
        stages.join(","),
        colors.join(","),
        depth,
        dynamics,
        input,
        raster
    );
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("pipelines.tsv"))
    {
        let _ = f.write_all(line.as_bytes());
    }
}
