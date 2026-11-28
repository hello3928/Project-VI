//! The registry as `vi-image`'s import [`Resolver`].
//!
//! [`HleResolver`] answers each import with [`crate::resolve_with`]: our
//! implementations and stubs are [`Provider::Hle`], host functions (our
//! pass-through entries and DLLs the [`HostPolicy`] allows) are
//! [`Provider::Host`], found with `GetProcAddress` on the host DLL. All
//! else is [`Resolution::Unresolved`]: exports of the title's own DLLs are
//! the image crate's to resolve, and it chains its resolvers so.

use vi_image::pe::ImportSymbol;
use vi_image::{Provider, Resolution, Resolver};

use crate::host::HostPolicy;
use crate::registry::{self, Class, Symbol};

/// Resolves title imports against this crate's table and the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HleResolver {
    policy: HostPolicy,
}

impl HleResolver {
    /// A resolver that lets the title reach the host DLLs `policy` allows.
    #[must_use]
    pub const fn new(policy: HostPolicy) -> Self {
        Self { policy }
    }
}

impl Resolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let symbol = match symbol {
            ImportSymbol::Name { name, .. } => Symbol::Name(name),
            ImportSymbol::Ordinal(ordinal) => Symbol::Ordinal(*ordinal),
        };
        match registry::resolve_with(&self.policy, dll, symbol) {
            registry::Resolution::Found { address, class } => Resolution::Found {
                address,
                provider: match class {
                    Class::Implemented | Class::Stub => Provider::Hle,
                    Class::HostPassThrough => Provider::Host,
                },
            },
            registry::Resolution::Missing => Resolution::Unresolved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(text: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: text.into(),
        }
    }

    #[test]
    fn our_functions_are_hle_and_host_functions_are_host() {
        let resolver = HleResolver::default();
        let ours = resolver.resolve("KERNEL32.dll", &name("CreateEventW"));
        assert!(matches!(
            ours,
            Resolution::Found {
                provider: Provider::Hle,
                ..
            }
        ));
        let host = resolver.resolve("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep"));
        assert!(matches!(
            host,
            Resolution::Found {
                provider: Provider::Host,
                ..
            }
        ));
        // kernel32's ordinals start at 1 on every Windows 10 and 11 build.
        let by_ordinal = resolver.resolve("kernel32.dll", &ImportSymbol::Ordinal(1));
        assert!(matches!(
            by_ordinal,
            Resolution::Found {
                provider: Provider::Host,
                ..
            }
        ));
    }

    #[test]
    fn title_dlls_and_refused_host_dlls_are_unresolved() {
        let resolver = HleResolver::new(HostPolicy::NONE);
        assert_eq!(
            resolver.resolve("titlelib.dll", &name("Init")),
            Resolution::Unresolved
        );
        assert_eq!(
            resolver.resolve("kernel32.dll", &name("Beep")),
            Resolution::Unresolved
        );
        assert_eq!(
            resolver.resolve("xmem.dll", &name("XMemNoSuchFunction")),
            Resolution::Unresolved
        );
    }
}
