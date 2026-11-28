//! The title's manifest (`MicrosoftGame.config` beside its executable):
//! what the runtime areas say about the title.
//!
//! **The console's contract.** The manifest is XML: `Game/TitleId` (hex),
//! `Game/StoreId`, `Game/Identity` (`Name` and `Version` attributes) and
//! `Game/PersistentLocalStorage/SizeMB`, among others the runtime reads.
//!
//! **What we do.** The file is read once (at most [`MAX_MANIFEST`] bytes)
//! and walked with an explicit element stack ([`MAX_DEPTH`] deep):
//! comments, declarations and CDATA are skipped, the predefined entities
//! decoded in values. A field the manifest lacks is zero or empty, and
//! a title without a manifest gets [`Manifest::default`].
//!
//! **What is unknown.** Namespaced element names; they are matched as
//! written.

use std::path::Path;

/// The largest manifest read, in bytes.
pub(crate) const MAX_MANIFEST: u64 = 1 << 20;
/// The deepest element nesting followed.
pub(crate) const MAX_DEPTH: usize = 32;
/// The most tags looked at.
const MAX_TAGS: usize = 1 << 16;
/// The file's name.
pub(crate) const FILE: &str = "MicrosoftGame.config";
/// The persistent local storage quota when the manifest names none, as
/// the console's default.
pub(crate) const DEFAULT_STORAGE_MB: u64 = 4096;

/// What the manifest says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Manifest {
    /// `Game/TitleId`.
    pub title_id: u32,
    /// `Game/StoreId`.
    pub store_id: String,
    /// `Game/Identity@Name`.
    pub identity_name: String,
    /// `Game/Identity@Version`.
    pub version: String,
    /// `Game/PersistentLocalStorage/SizeMB`, in bytes.
    pub storage_bytes: u64,
}

impl Default for Manifest {
    /// No manifest: no ids, the default storage quota.
    fn default() -> Self {
        Self {
            title_id: 0,
            store_id: String::new(),
            identity_name: String::new(),
            version: String::new(),
            storage_bytes: DEFAULT_STORAGE_MB << 20,
        }
    }
}

impl Manifest {
    /// The manifest in `folder`; the default if it cannot be read.
    pub(crate) fn read(folder: &Path) -> Self {
        let path = folder.join(FILE);
        let text = std::fs::File::open(&path).and_then(|file| {
            use std::io::Read as _;
            let mut text = String::new();
            file.take(MAX_MANIFEST).read_to_string(&mut text)?;
            Ok(text)
        });
        match text {
            Ok(text) => {
                let manifest = Self::parse(&text);
                tracing::info!(
                    title_id = format_args!("{:08X}", manifest.title_id),
                    store_id = manifest.store_id,
                    storage_mb = manifest.storage_bytes >> 20,
                    "title manifest"
                );
                manifest
            }
            Err(error) => {
                tracing::info!(path = %path.display(), %error, "no title manifest");
                Self::default()
            }
        }
    }

    /// The manifest in `text`.
    pub(crate) fn parse(text: &str) -> Self {
        let mut manifest = Self::default();
        walk(text, &mut |path, tag, body| match path {
            "Game/TitleId" => {
                manifest.title_id = u32::from_str_radix(body.trim(), 16).unwrap_or(0);
            }
            "Game/StoreId" => body.trim().clone_into(&mut manifest.store_id),
            "Game/Identity" => {
                manifest.identity_name = attribute(tag, "Name").unwrap_or_default();
                manifest.version = attribute(tag, "Version").unwrap_or_default();
            }
            "Game/PersistentLocalStorage/SizeMB" => {
                if let Ok(mb) = body.trim().parse::<u64>() {
                    manifest.storage_bytes = mb.saturating_mul(1 << 20);
                }
            }
            _ => {}
        });
        manifest
    }
}

/// Calls `visit(path, tag, text)` for each element of `text`: its path
/// from the root (`Game/TitleId`), its opening tag and its text up to its
/// first child, entities decoded.
fn walk(text: &str, visit: &mut dyn FnMut(&str, &str, &str)) {
    let mut path: Vec<&str> = Vec::with_capacity(MAX_DEPTH);
    let mut rest = text;
    for _ in 0..MAX_TAGS {
        let Some(open) = rest.find('<') else { return };
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|at| at + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|at| at + 3)
        } else {
            tag_end(rest)
        };
        let Some(end) = end else { return };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|open| *open == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        if path.len() == MAX_DEPTH {
            return;
        }
        path.push(name);
        visit(&path.join("/"), tag, &decode(&body_text(rest)));
        if tag.ends_with('/') {
            path.pop();
        }
    }
}

/// The text before an element's first child or end, comments skipped.
fn body_text(rest: &str) -> String {
    let mut out = String::new();
    let mut rest = rest;
    for _ in 0..MAX_TAGS {
        let Some(open) = rest.find('<') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open]);
        if !rest[open..].starts_with("<!--") {
            break;
        }
        let Some(end) = rest[open..].find("-->") else {
            break;
        };
        rest = &rest[open + end + 3..];
    }
    out
}

/// `text` with the predefined entities decoded.
fn decode(text: &str) -> String {
    [
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&apos;", "'"),
        ("&amp;", "&"),
    ]
    .iter()
    .fold(text.to_owned(), |text, (entity, plain)| {
        text.replace(entity, plain)
    })
}

/// Where the tag that starts `text` ends, past its `>`; a `>` inside a
/// quoted attribute value is part of the value.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (at, c) in text.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(open), _) if c == open => quote = None,
            (None, '>') => return Some(at + 1),
            _ => {}
        }
    }
    None
}

/// The value of attribute `name` in an opening tag.
fn attribute(tag: &str, name: &str) -> Option<String> {
    let mut rest = tag;
    for _ in 0..MAX_TAGS {
        let at = rest.find(name)?;
        let before = rest[..at].chars().next_back();
        let after = rest[at + name.len()..].trim_start();
        rest = &rest[at + name.len()..];
        if !before.is_some_and(char::is_whitespace) {
            continue;
        }
        let Some(value) = after.strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let quote = value.chars().next().filter(|c| *c == '"' || *c == '\'')?;
        let value = &value[1..];
        let end = value.find(quote)?;
        return Some(decode(&value[..end]));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version="1.0"?>
        <Game configVersion="1">
          <!-- <TitleId>00000000</TitleId> -->
          <Identity Name="Example.Title" Publisher="CN=x" Version="1.2.3.0"/>
          <TitleId><!-- generated -->1234ABCD</TitleId>
          <StoreId>9ABC&amp;D</StoreId>
          <PersistentLocalStorage><SizeMB>512</SizeMB></PersistentLocalStorage>
        </Game>"#;

    #[test]
    fn the_fields_the_areas_read_come_from_the_manifest() {
        let manifest = Manifest::parse(SAMPLE);
        assert_eq!(manifest.title_id, 0x1234_ABCD);
        assert_eq!(manifest.store_id, "9ABC&D");
        assert_eq!(manifest.identity_name, "Example.Title");
        assert_eq!(manifest.version, "1.2.3.0");
        assert_eq!(manifest.storage_bytes, 512 << 20);
    }

    #[test]
    fn a_manifest_without_the_fields_gives_defaults() {
        let manifest = Manifest::parse("<Game><Other>1</Other></Game>");
        assert_eq!(manifest.title_id, 0);
        assert_eq!(manifest.storage_bytes, DEFAULT_STORAGE_MB << 20);
        let unterminated = Manifest::parse("<Game><TitleId>1");
        assert_eq!(unterminated.title_id, 1);
    }

    #[test]
    fn a_folder_without_a_manifest_reads_as_the_default() {
        let folder = tempfile::tempdir().unwrap();
        assert_eq!(Manifest::read(folder.path()), Manifest::default());
        std::fs::write(folder.path().join(FILE), SAMPLE).unwrap();
        assert_eq!(Manifest::read(folder.path()).title_id, 0x1234_ABCD);
    }

    #[test]
    fn deep_nesting_stops_at_the_bound() {
        let deep = "<a>".repeat(MAX_DEPTH + 10);
        let mut seen = 0;
        walk(&deep, &mut |_, _, _| seen += 1);
        assert_eq!(seen, MAX_DEPTH);
    }
}
