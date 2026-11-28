//! Writes PE32+ files from sections and data directories: headers at file
//! offset 0 (`0x400` bytes), each section's raw data after them, aligned
//! to `0x200`, sections at `0x1000` alignment in memory.

/// File alignment of written images.
pub const FILE_ALIGNMENT: u32 = 0x200;
/// Section alignment of written images.
pub const SECTION_ALIGNMENT: u32 = 0x1000;
/// Bytes of headers.
pub const HEADERS_SIZE: u32 = 0x400;
/// Where the NT headers start.
pub const NT_HEADERS: usize = 0x40;
/// Where the optional header starts.
pub const OPTIONAL_HEADER: usize = NT_HEADERS + 24;
/// Where the section table starts.
pub const SECTION_TABLE: usize = OPTIONAL_HEADER + 240;

/// A section's bytes, written by offset.
#[derive(Debug, Clone)]
pub struct Bytes {
    data: Vec<u8>,
    used: Option<u32>,
}

impl Bytes {
    pub fn new(len: usize) -> Self {
        Self {
            data: vec![0; len],
            used: None,
        }
    }

    pub fn put(&mut self, at: u32, bytes: &[u8]) {
        let at = at as usize;
        self.data[at..at + bytes.len()].copy_from_slice(bytes);
    }

    pub fn put_u16(&mut self, at: u32, value: u16) {
        self.put(at, &value.to_le_bytes());
    }

    pub fn put_u32(&mut self, at: u32, value: u32) {
        self.put(at, &value.to_le_bytes());
    }

    pub fn put_i32(&mut self, at: u32, value: i32) {
        self.put(at, &value.to_le_bytes());
    }

    pub fn put_u64(&mut self, at: u32, value: u64) {
        self.put(at, &value.to_le_bytes());
    }

    pub fn put_c_str(&mut self, at: u32, text: &str) {
        self.put(at, text.as_bytes());
        self.put(at + u32::try_from(text.len()).unwrap(), &[0]);
    }

    /// Records how many leading bytes a table uses (for its directory size).
    pub fn mark_used(&mut self, len: u32) {
        self.used = Some(len);
    }

    pub fn len_used(&self) -> u32 {
        self.used.unwrap_or(u32::try_from(self.data.len()).unwrap())
    }
}

struct SectionSpec {
    name: [u8; 8],
    rva: u32,
    data: Vec<u8>,
    characteristics: u32,
}

/// A PE32+ image being written.
pub struct PeWriter {
    pub image_base: u64,
    pub machine: u16,
    pub magic: u16,
    pub characteristics: u16,
    pub dll_characteristics: u16,
    pub entry: u32,
    sections: Vec<SectionSpec>,
    directories: [(u32, u32); 16],
}

impl PeWriter {
    /// An x86-64 executable linked for `image_base`, relocatable, with no
    /// sections yet.
    pub fn new(image_base: u64) -> Self {
        Self {
            image_base,
            machine: 0x8664,
            magic: 0x20B,
            characteristics: 0x0022,
            dll_characteristics: 0x0160,
            entry: 0,
            sections: Vec::new(),
            directories: [(0, 0); 16],
        }
    }

    pub fn section(&mut self, name: [u8; 8], rva: u32, data: Bytes, characteristics: u32) {
        self.sections.push(SectionSpec {
            name,
            rva,
            data: data.data,
            characteristics,
        });
    }

    pub fn directory(&mut self, index: usize, rva: u32, size: u32) {
        self.directories[index] = (rva, size);
    }

    /// The file offset the next section's raw data will get.
    pub fn next_raw_offset(&self) -> u32 {
        self.sections.iter().fold(HEADERS_SIZE, |offset, section| {
            offset + raw_size(section.data.len())
        })
    }

    fn size_of_image(&self) -> u32 {
        let ends = self.sections.iter().map(|s| {
            s.rva
                + u32::try_from(s.data.len())
                    .unwrap()
                    .next_multiple_of(SECTION_ALIGNMENT)
        });
        ends.max().unwrap_or(SECTION_ALIGNMENT)
    }

    /// The file's bytes.
    pub fn build(&self) -> Vec<u8> {
        let mut file = vec![0u8; HEADERS_SIZE as usize];
        file[0..2].copy_from_slice(b"MZ");
        put32(&mut file, 0x3C, u32::try_from(NT_HEADERS).unwrap());
        file[NT_HEADERS..NT_HEADERS + 4].copy_from_slice(b"PE\0\0");
        let fh = NT_HEADERS + 4;
        put16(&mut file, fh, self.machine);
        put16(
            &mut file,
            fh + 2,
            u16::try_from(self.sections.len()).unwrap(),
        );
        put16(&mut file, fh + 16, 240);
        put16(&mut file, fh + 18, self.characteristics);
        self.optional_header(&mut file);
        let mut raw = HEADERS_SIZE;
        for (index, section) in self.sections.iter().enumerate() {
            let at = SECTION_TABLE + index * 40;
            let len = u32::try_from(section.data.len()).unwrap();
            file[at..at + 8].copy_from_slice(&section.name);
            put32(&mut file, at + 8, len);
            put32(&mut file, at + 12, section.rva);
            put32(&mut file, at + 16, raw_size(section.data.len()));
            put32(&mut file, at + 20, raw);
            put32(&mut file, at + 36, section.characteristics);
            raw += raw_size(section.data.len());
        }
        for section in &self.sections {
            file.extend_from_slice(&section.data);
            file.resize(file.len().next_multiple_of(FILE_ALIGNMENT as usize), 0);
        }
        file
    }

    fn optional_header(&self, file: &mut [u8]) {
        let o = OPTIONAL_HEADER;
        put16(file, o, self.magic);
        put32(file, o + 16, self.entry);
        file[o + 24..o + 32].copy_from_slice(&self.image_base.to_le_bytes());
        put32(file, o + 32, SECTION_ALIGNMENT);
        put32(file, o + 36, FILE_ALIGNMENT);
        put16(file, o + 40, 6);
        put16(file, o + 48, 6);
        put32(file, o + 56, self.size_of_image());
        put32(file, o + 60, HEADERS_SIZE);
        put16(file, o + 68, 3);
        put16(file, o + 70, self.dll_characteristics);
        file[o + 72..o + 80].copy_from_slice(&0x10_0000u64.to_le_bytes());
        file[o + 80..o + 88].copy_from_slice(&0x1000u64.to_le_bytes());
        file[o + 88..o + 96].copy_from_slice(&0x10_0000u64.to_le_bytes());
        file[o + 96..o + 104].copy_from_slice(&0x1000u64.to_le_bytes());
        put32(file, o + 108, 16);
        for (index, (rva, size)) in self.directories.iter().enumerate() {
            put32(file, o + 112 + index * 8, *rva);
            put32(file, o + 116 + index * 8, *size);
        }
    }
}

fn raw_size(len: usize) -> u32 {
    u32::try_from(len.next_multiple_of(FILE_ALIGNMENT as usize)).unwrap()
}

pub fn put16(file: &mut [u8], at: usize, value: u16) {
    file[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

pub fn put32(file: &mut [u8], at: usize, value: u32) {
    file[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn get32(file: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(file[at..at + 4].try_into().unwrap())
}
