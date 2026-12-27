//! The SPIR-V version a description asks for: the device's Vulkan version decides, capped at the
//! translator's ceiling (1.5) and at the consumer's declared ceiling where it set one; the
//! profile carries the answer, and the fingerprint holds it.

use super::*;
use crate::device::requirements::SpirvVersion;

/// Vulkan 1.2 accepts SPIR-V 1.5, the translator's ceiling; Vulkan 1.3 accepts 1.6, which the
/// translator does not emit. A description that sets no ceiling therefore emits 1.5 on both.
#[test]
fn the_vulkan_version_caps_the_emitted_version_at_1_5() {
    assert_eq!(
        DeviceDescription::new(ApiVersion::V1_2).spirv_version(),
        SpirvVersion::V1_5
    );
    assert_eq!(
        DeviceDescription::new(ApiVersion::V1_3).spirv_version(),
        SpirvVersion::V1_5
    );
    assert_eq!(
        SpirvVersion::max_for(ApiVersion::V1_3),
        SpirvVersion::EMITTED_MAX
    );
    assert_eq!(SpirvVersion::max_for(ApiVersion::V1_2), SpirvVersion::V1_5);
}

/// A declared ceiling lowers the emitted version; a ceiling above the device's Vulkan version
/// does not lift it, and no ceiling ever lifts it past the translator's own.
#[test]
fn a_declared_ceiling_lowers_the_emitted_version() {
    let mut d = DeviceDescription::new(ApiVersion::V1_3);
    d.spirv_version_ceiling = Some(SpirvVersion::V1_3);
    assert_eq!(d.spirv_version(), SpirvVersion::V1_3);
    // Vulkan 1.1 accepts SPIR-V 1.3 alone: a 1.5 ceiling does not raise it.
    let mut old = DeviceDescription::new(ApiVersion { major: 1, minor: 1 });
    old.spirv_version_ceiling = Some(SpirvVersion::V1_5);
    assert_eq!(old.spirv_version(), SpirvVersion::V1_3);
    // A 1.3 ceiling on a 1.1 device is already the ceiling.
    old.spirv_version_ceiling = Some(SpirvVersion::V1_3);
    assert_eq!(old.spirv_version(), SpirvVersion::V1_3);
}

/// The profile carries the description's version, and two profiles that differ only in it have
/// different fingerprints, so their artifacts never share a cache entry.
#[test]
fn the_profile_carries_the_version_and_its_fingerprint() {
    let plain = profile("runtime-floor");
    let mut capped = plain.clone();
    capped.spirv_version_ceiling = Some(SpirvVersion::V1_3);
    let a = Device::from_queries(plain).expect("floor device");
    let b = Device::from_queries(capped).expect("capped floor device");
    assert_eq!(a.profile().spirv_version(), SpirvVersion::V1_5);
    assert_eq!(b.profile().spirv_version(), SpirvVersion::V1_3);
    assert_ne!(a.profile().fingerprint(), b.profile().fingerprint());
}
