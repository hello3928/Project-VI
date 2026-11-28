use super::*;

fn desc(width: u64, height: u32, mips: u16, format: u32, layout: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: TEXTURE_2D,
        alignment: 0,
        width,
        height,
        depth_or_array: 1,
        mips,
        format,
        samples: 1,
        quality: 0,
        layout,
        flags: 0,
    }
}

/// Method `slot` of a computer, as the title calls it.
fn slot<T: Copy>(c: *mut Computer, index: usize) -> T {
    // SAFETY: a live computer.
    let methods = unsafe { (*c).methods };
    // SAFETY: `T` is the slot's type.
    unsafe { std::mem::transmute_copy(&methods.0[index]) }
}

fn create(d: &ResourceDesc) -> *mut Computer {
    let mut c = std::ptr::null_mut();
    // SAFETY: locals.
    assert_eq!(unsafe { xg_create_texture_computer(d, &raw mut c) }, S_OK);
    c
}

fn drop_computer(c: *mut Computer) {
    let release: unsafe extern "system" fn(*mut Computer) -> u32 = slot(c, 1);
    // SAFETY: the reference made by `create`.
    assert_eq!(unsafe { release(c) }, 0);
}

#[test]
fn suggestions_follow_the_use() {
    let mut out = 0;
    let mut d = desc(256, 256, 1, 98, 0);
    // SAFETY: locals.
    let got = unsafe { xg_suggest_swizzle_mode(&raw const d, 0, &raw mut out) };
    assert_eq!(got, S_OK);
    assert_eq!(out, 0x105);
    d.flags = ALLOW_RENDER_TARGET;
    // SAFETY: locals.
    unsafe { xg_suggest_swizzle_mode(&raw const d, 0, &raw mut out) };
    assert_eq!(out, 0x11b);
    d.flags = ALLOW_DEPTH_STENCIL;
    // SAFETY: locals.
    unsafe { xg_suggest_swizzle_mode(&raw const d, 0, &raw mut out) };
    assert_eq!(out, 0x118);
    d.dimension = TEXTURE_1D;
    // SAFETY: locals.
    unsafe { xg_suggest_swizzle_mode(&raw const d, 0, &raw mut out) };
    assert_eq!(out, 0x100);
    // SAFETY: a null description is refused.
    let got = unsafe { xg_suggest_swizzle_mode(std::ptr::null(), 0, &raw mut out) };
    assert_eq!(got, E_INVALIDARG);
}

#[test]
fn a_bc7_texture_lays_out_as_the_console_does() {
    // 256x256 BC7, full chain, 64 KiB display mode.
    let c = create(&desc(256, 256, 0, 98, 0x10a));
    let get: unsafe extern "system" fn(*const Computer, *mut LayoutOut) -> HRESULT = slot(c, 2);
    // SAFETY: plain integers; all zeroes is valid.
    let mut l: Box<LayoutOut> = Box::new(unsafe { std::mem::zeroed() });
    // SAFETY: a live computer and room for the layout.
    assert_eq!(unsafe { get(c, &raw mut *l) }, S_OK);
    assert_eq!(
        (l.size, l.alignment, l.mips, l.planes),
        (131_072, 65_536, 9, 1)
    );
    let p = &l.plane[0];
    assert_eq!(
        (p.standard_mips, p.tail_mips, p.element_bytes, p.usage),
        (1, 8, 16, 1)
    );
    assert_eq!(
        (p.mips[0].offset, p.mips[0].pitch_bytes, p.mips[0].in_tail),
        (65_536, 1024, 0)
    );
    assert_eq!(
        (p.mips[1].offset, p.mips[1].in_tail, p.mips[1].swizzle),
        (32_768, 1, 2)
    );
    assert_eq!(p.mips[0].texels, [256, 256]);
    assert_eq!(p.mips[0].elements, [64, 64]);
    copies_round_trip(c, p);
    drop_computer(c);
}

fn copies_round_trip(c: *mut Computer, p: &PlaneOut) {
    type Into = unsafe extern "system" fn(
        *const Computer,
        *mut u8,
        u32,
        u32,
        *const u8,
        u32,
        u32,
    ) -> HRESULT;
    type From = unsafe extern "system" fn(
        *const Computer,
        *mut u8,
        u32,
        u32,
        u32,
        *const u8,
        u32,
        u32,
    ) -> HRESULT;
    let (into, from): (Into, From) = (slot(c, 8), slot(c, 9));
    let mut tiled = vec![0_u8; 131_072];
    for mip in 0..9_u32 {
        let m = &p.mips[mip as usize];
        let row = m.elements[0] * 16;
        let rows: Vec<u8> = (0..row * m.elements[1])
            .map(|i| u8::try_from((i ^ mip) & 0xff).unwrap())
            .collect();
        // SAFETY: the whole texture and our rows.
        let got = unsafe { into(c, tiled.as_mut_ptr(), 0, mip, rows.as_ptr(), row, 0) };
        assert_eq!(got, S_OK);
        let mut back = vec![0_u8; rows.len()];
        // SAFETY: as above.
        let got = unsafe { from(c, back.as_mut_ptr(), 0, mip, 0, tiled.as_ptr(), row, 0) };
        assert_eq!(got, S_OK);
        assert_eq!(back, rows, "mip {mip}");
    }
    // A row pitch too small for a row is refused.
    let rows = vec![0_u8; 64 * 16 * 64];
    // SAFETY: as above.
    let got = unsafe { into(c, tiled.as_mut_ptr(), 0, 0, rows.as_ptr(), 8, 0) };
    assert_eq!(got, E_INVALIDARG);
}

#[test]
fn the_64k_tiling_puts_the_tail_first() {
    type Tiling = unsafe extern "system" fn(
        *const Computer,
        *mut u32,
        *mut PackedMips,
        *mut [u32; 3],
        *mut u32,
        u32,
        *mut SubresourceTiling,
    ) -> HRESULT;
    let c = create(&desc(256, 256, 0, 98, 0x10a));
    let tiling: Tiling = slot(c, 10);
    let (mut tiles, mut shape, mut n) = (0, [0; 3], 4);
    let mut packed = PackedMips::default();
    let mut subs = [SubresourceTiling::default(); 4];
    // SAFETY: a live computer and locals.
    let result = unsafe {
        tiling(
            c,
            &raw mut tiles,
            &raw mut packed,
            &raw mut shape,
            &raw mut n,
            0,
            subs.as_mut_ptr(),
        )
    };
    assert_eq!(result, S_OK);
    assert_eq!(
        (tiles, packed.standard, packed.packed, packed.tiles),
        (2, 1, 8, 1)
    );
    assert_eq!((shape, n, subs[0].start), ([256, 256, 1], 1, 1));
    drop_computer(c);
    let small = create(&desc(256, 256, 0, 98, 0x105));
    let tiling: Tiling = slot(small, 10);
    let null = std::ptr::null_mut();
    // SAFETY: 4 KiB modes fail before any write.
    let got = unsafe { tiling(small, null, null.cast(), null.cast(), null, 0, null.cast()) };
    assert_eq!(got, E_FAIL);
    drop_computer(small);
}

#[test]
fn element_offsets_follow_the_layout() {
    type Offset =
        unsafe extern "system" fn(*const Computer, u32, u32, u64, u32, u32, u32, *mut u32) -> u64;
    // 128x4 of 8-byte elements, linear rows of 1 KiB.
    let c = create(&desc(128, 4, 1, 11, 0x100));
    let offset: Offset = slot(c, 6);
    let mut bit = 7;
    // SAFETY: a live computer and a local.
    let got = unsafe { offset(c, 0, 0, 3, 1, 0, 0, &raw mut bit) };
    assert_eq!(got, (128 + 3) * 8);
    assert_eq!(bit, 0);
    // SAFETY: as above.
    let got = unsafe { offset(c, 0, 0, 128, 0, 0, 0, std::ptr::null_mut()) };
    assert_eq!(got, 0);
    // SAFETY: as above.
    let got = unsafe { offset(c, 1, 0, 0, 0, 0, 0, std::ptr::null_mut()) };
    assert_eq!(got, 0, "no second plane");
    drop_computer(c);
}

#[test]
fn depth_stencil_is_two_planes() {
    let mut d = desc(1920, 1080, 1, 20, 0);
    d.flags = ALLOW_DEPTH_STENCIL;
    let t = texture(&d).unwrap();
    assert_eq!(t.planes.len(), 2);
    assert!(!t.planes[0].stencil && t.planes[1].stencil);
    assert_eq!(t.planes[1].offset % t.planes[1].layout.alignment(), 0);
    assert!(t.planes[1].offset >= t.planes[0].layout.size());
    assert_eq!(t.size, t.planes[1].offset + t.planes[1].layout.size());
    let c = create(&d);
    // SAFETY: plain integers; all zeroes is valid.
    let l = layout_of(unsafe { &*c });
    assert_eq!(
        (l.plane[0].usage, l.plane[1].usage, l.plane[1].element_bytes),
        (7, 8, 1)
    );
    drop_computer(c);
}

#[test]
fn bad_descriptions_fail_and_computers_are_counted() {
    let mut c = std::ptr::null_mut();
    let bad = desc(256, 256, 1, 0, 0x10a);
    // SAFETY: locals.
    let got = unsafe { xg_create_texture_computer(&raw const bad, &raw mut c) };
    assert_eq!(got, E_INVALIDARG);
    let bad = desc(256, 256, 1, 28, 0x103);
    // SAFETY: locals.
    let got = unsafe { xg_create_texture_computer(&raw const bad, &raw mut c) };
    assert_eq!(got, E_INVALIDARG);
    let too_many = desc(1 << 15, 1, 0, 28, 0x100);
    assert!(texture(&too_many).is_none());
    let before = COMPUTERS.alive();
    let c = create(&desc(64, 64, 1, 28, 0x105));
    assert!(COMPUTERS.alive() > before || COMPUTERS.alive() > 0);
    drop_computer(c);
}
