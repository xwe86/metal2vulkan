//! The SPIR-V 1.3 emission target: a builder set to 1.3 (a device profile that asks for it)
//! writes the 1.3 header and lowers the 1.4/1.5-only constructs; a builder that is not set stays
//! on 1.5, the default every profile emits.

use crate::device::requirements::SpirvVersion;
use crate::spirv::builder::constructs::{LoopCtx, LoopSpec};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::ir::{ExecMode, ExecModel, IoDir, MemAccess, StorageClass, Type, Unrolling};
use crate::spirv::testing::spirv_dis;
use crate::spv::{BuiltIn, Op};

use super::{assert_spirv_valid, compute, cval, int, ssbo, vec};

/// A module built without a version set is SPIR-V 1.5, the version every profile emitted before
/// the version became a profile field; setting 1.3 moves it to 1.3.
#[test]
fn the_builder_emits_1_5_unless_it_is_set_to_1_3() {
    let mut b = ModuleBuilder::new();
    assert_eq!(b.spirv_version(), SpirvVersion::V1_5);
    b.set_spirv_version(SpirvVersion::V1_3);
    assert_eq!(b.spirv_version(), SpirvVersion::V1_3);
}

/// The header's second word is the version the builder was set to.
#[test]
fn the_header_carries_the_builders_version() {
    for (version, word) in [
        (SpirvVersion::V1_5, 0x0001_0500u32),
        (SpirvVersion::V1_3, 0x0001_0300u32),
    ] {
        let mut b = ModuleBuilder::new();
        b.set_spirv_version(version);
        let u = int(&mut b, 32, false);
        let buffer = ssbo(&mut b, 0, u, 4);
        let main = compute(&mut b, |f| {
            let i = cval(f, u, 0);
            let p = super::elem_ptr(f, buffer, i);
            f.store(p, i, MemAccess::default()).expect("store");
        });
        b.entry(
            ExecModel::GLCompute,
            main,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .expect("entry");
        let m = b.finalize().expect("finalize");
        assert_eq!(m.spirv_version(), version);
        let r = crate::spirv::serialize::serialize(m).expect("serialize");
        assert_eq!(r.words[1], word);
    }
}

/// A module with a composite `OpSelect`, a vector `OpSelect` on a scalar condition, and a
/// `PartialCount` loop, emitted for 1.3, must emit only SPIR-V 1.3 constructs and pass `spirv-val`.
#[test]
fn composite_selects_vector_conditions_and_partial_count_are_lowered() {
    let mut b = ModuleBuilder::new();
    b.set_spirv_version(SpirvVersion::V1_3);
    let u = int(&mut b, 32, false);
    let v2 = vec(&mut b, u, 2);
    let pair = b
        .ty(Type::Struct {
            members: [u, u].into(),
            layout: None,
        })
        .expect("pair");
    let buffer = ssbo(&mut b, 0, u, 4);
    let main = compute(&mut b, |f| {
        let bool_ty = f.bool_ty(1).expect("bool");
        let flag = f.local_var(bool_ty, None).expect("flag");
        let cond = f
            .load(f.var_ptr(flag).expect("flag ptr"), MemAccess::default())
            .expect("cond");
        let a = cval(f, u, 7);
        let c = cval(f, u, 11);
        let va = f.composite_construct(v2, &[a, c]).expect("vector a");
        let vb = f.composite_construct(v2, &[c, a]).expect("vector b");
        let sa = f.composite_construct(pair, &[a, c]).expect("struct a");
        let sb = f.composite_construct(pair, &[c, a]).expect("struct b");
        let picked = f.select(cond, sa, sb).expect("composite select");
        let vpicked = f.select(cond, va, vb).expect("vector select");
        let i = cval(f, u, 0);
        let p = super::elem_ptr(f, buffer, i);
        let fields = f.composite_extract(picked, &[0]).expect("extract");
        f.store(p, fields, MemAccess::default()).expect("store");
        let vp = f
            .composite_extract(vpicked, &[0])
            .expect("vector extract");
        f.store(p, vp, MemAccess::default()).expect("store");
        f.loop_(
            &mut (),
            LoopSpec {
                exit_sel: None,
                unrolling: Unrolling::PartialCount(4),
            },
            Box::new(|f, _, lc: &LoopCtx| lc.break_(f)),
        )
        .expect("loop");
    });
    b.entry(ExecModel::GLCompute, main, vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }]).expect("entry");
    let m = b.finalize().expect("finalize");
    let words = assert_spirv_valid(m);
    assert_eq!(words[1], SpirvVersion::V1_3.as_raw());
    let dis = spirv_dis(&words);
    assert!(!dis.contains("PartialCount"), "{dis}");
    assert!(dis.contains("OpLoopMerge") && dis.contains("DontUnroll"), "{dis}");
    // Every `OpSelect` in the module has a scalar or vector result, never a composite.
    let mut at = 5;
    let mut selects = 0;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        assert!(count > 0);
        if words[at] & 0xFFFF == Op::Select as u32 {
            selects += 1;
            let result_ty = words[at + 1];
            let mut ty_at = 5;
            let mut is_composite = false;
            while ty_at < at {
                let ty_count = (words[ty_at] >> 16) as usize;
                let op = words[ty_at] & 0xFFFF;
                if words[ty_at + 1] == result_ty
                    && matches!(op, 28 | 29 | 30 | 31)
                {
                    is_composite = true;
                    break;
                }
                ty_at += ty_count;
            }
            assert!(!is_composite, "composite OpSelect in {dis}");
        }
        at += count;
    }
    assert!(selects > 0, "no OpSelect in {dis}");
}

/// Under SPIR-V 1.3 `OpEntryPoint` lists only `Input` and `Output` globals, and a storage
/// buffer referenced by the entry is kept out of that interface.
#[test]
fn the_entry_interface_holds_only_stage_io_globals() {
    let mut b = ModuleBuilder::new();
    b.set_spirv_version(SpirvVersion::V1_3);
    let u = int(&mut b, 32, false);
    let buffer = ssbo(&mut b, 0, u, 4);
    let gid_ty = vec(&mut b, u, 3);
    let gid = b
        .builtin(BuiltIn::GlobalInvocationId, IoDir::Input, gid_ty)
        .expect("gid");
    let main = compute(&mut b, |f| {
        let i = cval(f, u, 0);
        let p = super::elem_ptr(f, buffer, i);
        f.store(p, i, MemAccess::default()).expect("store");
        let ptr = f.module().global_value(gid).expect("gid ptr");
        let _ = f.load(ptr, MemAccess::default()).expect("load");
    });
    b.entry(ExecModel::GLCompute, main, vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }]).expect("entry");
    let m = b.finalize().expect("finalize");
    let interface = m.interface().to_vec();
    assert!(!interface.contains(&buffer));
    assert!(interface.iter().all(|g| matches!(
        m.globals()[g.index()].class,
        StorageClass::Input | StorageClass::Output
    )));
    assert_spirv_valid(m);
}
