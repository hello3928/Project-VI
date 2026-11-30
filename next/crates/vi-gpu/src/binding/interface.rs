//! What a translated program declares it reads (`next/docs/shader-abi.md`,
//! "What a translation result declares"): `vi_shader`'s [`Interface`],
//! the one type both sides use, and what this crate needs of it: the
//! host stage it runs as ([`host_stage`]), whether it can be bound
//! ([`check`]), and an interface reading nothing ([`empty`]) for
//! programs of our own.

use crate::shader::Stage;

pub use vi_shader::hlsl::{
    ABI_VERSION, Components, FIRST_PROGRAM_CONSTANT, HOST_CONSTANT_DWORDS, HostConstant, Interface,
    MAX_FIXED_SAMPLERS, MAX_USER_DATA, PixelOutput, SamplerUse, Stage as ProgramStage, TextureDim,
    UserData, UserSource, VertexInput, ViewKind, ViewUse,
};

/// The pipeline stage a program of `stage` runs as.
#[must_use]
pub fn host_stage(stage: ProgramStage) -> Stage {
    match stage {
        ProgramStage::Vertex => Stage::Vertex,
        ProgramStage::Pixel => Stage::Pixel,
        ProgramStage::Compute => Stage::Compute,
        ProgramStage::Mesh => Stage::Mesh,
    }
}

/// An interface of `stage` reading nothing, of this crate's
/// [`ABI_VERSION`].
#[must_use]
pub fn empty(stage: ProgramStage, source_hash: u64) -> Interface {
    Interface {
        abi_version: ABI_VERSION,
        stage,
        entry: "main",
        profile: stage.profile(),
        wave_size: None,
        threads: [1, 1, 1],
        user_data: Vec::new(),
        views: Vec::new(),
        samplers: Vec::new(),
        view_slots: false,
        written_view_slots: false,
        sampler_slots: false,
        page_table: false,
        page_writes: false,
        view_strides: false,
        host_constants: Vec::new(),
        fixed_samplers: Vec::new(),
        vertex_inputs: Vec::new(),
        parameters: Vec::new(),
        packed: None,
        pixel_outputs: Vec::new(),
        mesh: None,
        lds_bytes: 0,
        source_hash,
    }
}

/// Why `interface` cannot be bound, if it cannot: another contract
/// version, a dword or table base past `b0`, a host constant past `b1`'s
/// dwords or of the host's own at another dword, or more fixed samplers
/// than a fixed-sampler table holds.
#[must_use]
pub fn check(interface: &Interface) -> Option<&'static str> {
    if interface.abi_version != ABI_VERSION {
        return Some("an interface of another binding contract version");
    }
    let past = |dword: u8| usize::from(dword) >= MAX_USER_DATA;
    if interface.user_data.iter().any(|u| past(u.dword)) {
        return Some("a user-data dword past b0");
    }
    let tables = interface.views.iter().map(|v| v.table_dword);
    if tables
        .chain(interface.samplers.iter().map(|s| s.table_dword))
        .any(past)
    {
        return Some("a table base past b0");
    }
    let misplaced = |&(dword, constant): &(u8, HostConstant)| {
        usize::from(dword) >= HOST_CONSTANT_DWORDS
            || constant
                .fixed_dword()
                .map_or(dword < FIRST_PROGRAM_CONSTANT, |fixed| fixed != dword)
    };
    if interface.host_constants.iter().any(misplaced) {
        return Some("a host constant at a dword the host does not give it");
    }
    if interface.fixed_samplers.len() > MAX_FIXED_SAMPLERS {
        return Some("more fixed samplers than a fixed-sampler table holds");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interface_of_another_version_or_past_b0_or_b1_is_refused() {
        let mut interface = empty(ProgramStage::Compute, 1);
        assert_eq!(check(&interface), None);
        interface.abi_version = ABI_VERSION + 1;
        assert!(check(&interface).is_some());
        interface.abi_version = ABI_VERSION;
        interface.views.push(ViewUse {
            table_dword: 32,
            index: Some(0),
            kind: ViewKind::Raw,
            writes: false,
        });
        assert!(check(&interface).is_some());
        interface.views.clear();
        interface.host_constants = vec![(2, HostConstant::VertexBase)];
        assert_eq!(check(&interface), None);
        interface.host_constants = vec![(3, HostConstant::VertexBase)];
        assert!(check(&interface).is_some(), "a fixed constant moved");
        let sampler = HostConstant::ImmediateSampler([0; 4]);
        interface.host_constants = vec![(3, sampler)];
        assert!(check(&interface).is_some(), "a program's own below 4");
        interface.host_constants = vec![(8, sampler)];
        assert!(check(&interface).is_some(), "past b1");
        interface.host_constants = vec![(7, sampler)];
        assert_eq!(check(&interface), None);
        interface.fixed_samplers = vec![[1, 0, 0, 0]; MAX_FIXED_SAMPLERS];
        assert_eq!(check(&interface), None, "a full fixed-sampler table");
        interface.fixed_samplers.push([2, 0, 0, 0]);
        assert!(check(&interface).is_some(), "past the table");
    }

    #[test]
    fn program_stages_run_as_their_pipeline_stages() {
        assert_eq!(host_stage(ProgramStage::Pixel), Stage::Pixel);
        assert_eq!(host_stage(ProgramStage::Mesh), Stage::Mesh);
    }
}
