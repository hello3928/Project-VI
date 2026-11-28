use std::io::Write;

use super::*;

/// The format's table file as the old crate keeps it (the asset policy's
/// one exception), read in place as a user's file would be.
fn shipped_tables() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../crates/pvi-formats/src/bcpack-tables.bin")
}

struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next().to_le_bytes()[0]).collect()
    }
}

fn zlib(data: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec_zlib(data, 6)
}

#[test]
fn zlib_decodes_without_tables_and_bcpack_is_refused() {
    let codecs = Codecs::new(TablesSource::Absent);
    let plain: Vec<u8> = (0..50_000_u32).map(|i| (i % 97).to_le_bytes()[0]).collect();
    let mut out = vec![0; plain.len()];
    assert_eq!(
        codecs.decompress(Compression::Zlib, &zlib(&plain), 0, &mut out),
        Ok(())
    );
    assert_eq!(out, plain);
    let mut bad = zlib(&plain);
    bad[10] ^= 0xFF;
    assert_eq!(
        codecs.decompress(Compression::Zlib, &bad, 0, &mut out),
        Err(DecompressError::Invalid)
    );
    for compression in [Compression::BcPack(1), Compression::ZlibThenBcPack(4)] {
        assert_eq!(
            codecs.decompress(compression, &[0; 16], 16, &mut out[..16]),
            Err(DecompressError::Unsupported)
        );
    }
    assert!(!codecs.has_tables());
}

#[test]
fn missing_or_wrong_table_files_leave_bcpack_refused() {
    let missing = Codecs::new(TablesSource::File(PathBuf::from("Z:/no/such/tables.bin")));
    assert!(!missing.has_tables());
    let mut wrong = tempfile::NamedTempFile::new().unwrap();
    wrong.write_all(&[0; 1000]).unwrap();
    let wrong = Codecs::new(TablesSource::File(wrong.path().to_path_buf()));
    assert!(!wrong.has_tables());
    let mut out = [0; 16];
    assert_eq!(
        wrong.decompress(Compression::BcPack(1), &[0; 16], 0, &mut out),
        Err(DecompressError::Unsupported)
    );
}

/// With the user's table file, `BCPack` and zlib-then-`BCPack` requests give
/// what `vi-formats`' decoder gives for the same stream.
#[test]
fn bcpack_requests_decode_as_vi_formats_does_with_the_users_tables() {
    let path = shipped_tables();
    if !path.is_file() {
        eprintln!("skipped: no table file at {}", path.display());
        return;
    }
    let codecs = Codecs::new(TablesSource::File(path.clone()));
    assert!(codecs.has_tables());
    let tables = Tables::parse(&std::fs::read(&path).unwrap()).unwrap();
    let mut direct = Decoder::new();
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let mut agreed = 0;
    for round in 0..60_usize {
        let number = [1, 3, 4, 5, 6, 7][round % 6];
        let format = BcFormat::from_number(number).unwrap();
        let stream = noise.bytes(64 + round * 37);
        let blocks = 1 + round % 16;
        let mut expected = vec![0_u8; blocks * format.block_bytes()];
        let want = direct
            .decode(&tables, format, &stream, &mut expected)
            .map_err(|_| DecompressError::Invalid);
        let mut out = vec![0_u8; expected.len()];
        let got = codecs.decompress(Compression::BcPack(number), &stream, 0, &mut out);
        assert_eq!(got, want, "round {round}");
        let packed = zlib(&stream);
        let mut out2 = vec![0_u8; expected.len()];
        let compression = Compression::ZlibThenBcPack(number);
        let got2 = codecs.decompress(compression, &packed, stream.len(), &mut out2);
        assert_eq!(got2, want, "round {round}");
        if want.is_ok() {
            assert_eq!((&out, &out2), (&expected, &expected), "round {round}");
            agreed += 1;
        }
        // Too small an intermediate buffer is a bad request.
        let short = codecs.decompress(compression, &packed, stream.len() - 1, &mut out2);
        assert_eq!(short, Err(DecompressError::Invalid));
    }
    assert!(agreed > 0, "some noise streams decode");
    let mut out = [0; 16];
    assert_eq!(
        codecs.decompress(Compression::BcPack(2), &[0; 16], 0, &mut out),
        Err(DecompressError::Invalid),
        "BC2 is not packed"
    );
}
