//! User-defined signal-strength types: partitions of the strengths
//! 0..=15 (plus optionally `Empty`, meaning no signal at all) into
//! groups that are treated as equivalent.
//!
//! ```text
//! Bool    := [0] | [1:15]
//! 4NumSys := [0:3] | [4:7] | [8:11] | [12:15]
//! Analog  := [0] | [1] | ... | [15]
//! Maybe   := Empty | [0] | [1:15]
//! ```
//!
//! Types annotate ports (`in:a:Bool`, `out:y:4NumSys` on marker signs).
//! An input type is a precondition: values in one group must be
//! indistinguishable to the part, which lets enumeration run over groups
//! instead of values. An output type is a classification that can be
//! verified. Output strengths are never rounded to a group representative;
//! types only group inputs and classify outputs.
//!
//! Definitions come from a config file and/or schematic metadata
//! (`RedpilerTypes`); config definitions override embedded ones, so a
//! shared schematic keeps its types but a local config can adjust them.

use std::collections::BTreeMap;
use std::fmt;

/// One group of a partition: a set of strengths, and whether it also
/// contains `Empty` (no signal / unconnected).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalGroup {
    /// Bitmask of strengths 0..=15 in this group.
    pub strengths: u16,
    pub empty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalType {
    pub name: String,
    pub groups: Vec<SignalGroup>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalTypeError(pub String);

impl fmt::Display for SignalTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "signal type error: {}", self.0)
    }
}

impl std::error::Error for SignalTypeError {}

type Result<T> = std::result::Result<T, SignalTypeError>;

fn err(message: impl Into<String>) -> SignalTypeError {
    SignalTypeError(message.into())
}

impl SignalType {
    /// Parse one definition: `Name := [0] | [1:15]`, with `Empty` allowed
    /// as a group of its own or combined, e.g. `Empty | [0] | [1:15]`.
    /// The groups must partition 0..=15 exactly.
    pub fn parse(definition: &str) -> Result<SignalType> {
        let (name, body) = definition
            .split_once(":=")
            .ok_or_else(|| err("expected `Name := ...`".to_owned()))?;
        let name = name.trim().to_owned();
        if name.is_empty()
            || name.len() > 64
            || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(err("invalid type name".to_owned()));
        }
        let mut groups = Vec::new();
        let mut covered = 0u16;
        let mut empty_covered = false;
        for part in body.split('|') {
            if groups.len() >= 17 {
                return Err(err(format!("{name}: too many groups")));
            }
            let part = part.trim();
            if part == "Empty" {
                if empty_covered {
                    return Err(err(format!("{name}: Empty appears twice")));
                }
                empty_covered = true;
                groups.push(SignalGroup {
                    strengths: 0,
                    empty: true,
                });
                continue;
            }
            let inner = part
                .strip_prefix('[')
                .and_then(|p| p.strip_suffix(']'))
                .ok_or_else(|| err(format!("{name}: expected `[..]` or `Empty`")))?;
            let mut strengths = 0u16;
            for item in inner.split(',') {
                let item = item.trim();
                let (lo, hi) = match item.split_once(':') {
                    Some((lo, hi)) => (parse_strength(lo)?, parse_strength(hi)?),
                    None => {
                        let value = parse_strength(item)?;
                        (value, value)
                    }
                };
                if lo > hi {
                    return Err(err(format!("{name}: empty range [{lo}:{hi}]")));
                }
                for strength in lo..=hi {
                    strengths |= 1 << strength;
                }
            }
            if strengths & covered != 0 {
                return Err(err(format!("{name}: groups overlap")));
            }
            covered |= strengths;
            groups.push(SignalGroup {
                strengths,
                empty: false,
            });
        }
        if covered != 0xffff {
            return Err(err(format!(
                "{name}: groups do not cover all strengths 0..=15"
            )));
        }
        Ok(SignalType { name, groups })
    }

    /// Index of the group containing `strength` (0..=15).
    pub fn group_of(&self, strength: u8) -> usize {
        self.groups
            .iter()
            .position(|group| group.strengths & (1 << strength.min(15)) != 0)
            .expect("partition covers all strengths")
    }

    /// Whether two strengths are equivalent under this type.
    pub fn equivalent(&self, a: u8, b: u8) -> bool {
        self.group_of(a) == self.group_of(b)
    }

    /// Whether `Empty` is distinguished from every strength. If no group
    /// contains Empty, an unconnected port is outside the type.
    pub fn has_empty(&self) -> bool {
        self.groups.iter().any(|group| group.empty)
    }

    /// Check that a one-input table respects this type on its input:
    /// strengths in one group must produce the same output. On failure,
    /// returns a refined type with the offending groups split by output,
    /// which is the finest partition of this type the table respects.
    pub fn check_input_table(&self, table: &[u8; 16]) -> std::result::Result<(), SignalType> {
        let mut refined_groups = Vec::new();
        let mut ok = true;
        for group in &self.groups {
            let mut by_output: BTreeMap<u8, u16> = BTreeMap::new();
            for strength in 0..16u8 {
                if group.strengths & (1 << strength) != 0 {
                    *by_output.entry(table[strength as usize]).or_default() |= 1 << strength;
                }
            }
            if by_output.len() > 1 {
                ok = false;
            }
            for (_, strengths) in by_output {
                refined_groups.push(SignalGroup {
                    strengths,
                    empty: false,
                });
            }
            if group.empty {
                refined_groups.push(SignalGroup {
                    strengths: 0,
                    empty: true,
                });
            }
        }
        if ok {
            Ok(())
        } else {
            Err(SignalType {
                name: self.name.clone(),
                groups: refined_groups,
            })
        }
    }

    /// The definition in config syntax, for embedding in schematic
    /// metadata or writing back to a config file.
    pub fn to_definition(&self) -> String {
        let parts: Vec<String> = self
            .groups
            .iter()
            .map(|group| {
                if group.empty && group.strengths == 0 {
                    "Empty".to_owned()
                } else {
                    let strengths: Vec<String> = (0..16u8)
                        .filter(|s| group.strengths & (1 << s) != 0)
                        .map(|s| s.to_string())
                        .collect();
                    format!("[{}]", strengths.join(","))
                }
            })
            .collect();
        format!("{} := {}", self.name, parts.join(" | "))
    }
}

fn parse_strength(text: &str) -> Result<u8> {
    let value: u8 = text
        .trim()
        .parse()
        .map_err(|_| err(format!("invalid strength `{}`", text.trim())))?;
    if value > 15 {
        return Err(err(format!("strength {value} out of range 0..=15")));
    }
    Ok(value)
}

/// A set of named signal types. Starts with the built-in `Bool` and
/// `Analog`; definitions from schematic metadata and then from the
/// config file override earlier ones by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalTypeRegistry {
    types: BTreeMap<String, SignalType>,
}

impl Default for SignalTypeRegistry {
    fn default() -> Self {
        let mut registry = SignalTypeRegistry {
            types: BTreeMap::new(),
        };
        registry
            .load_definitions("Bool := [0] | [1:15]\nAnalog := [0] | [1] | [2] | [3] | [4] | [5] | [6] | [7] | [8] | [9] | [10] | [11] | [12] | [13] | [14] | [15]")
            .expect("built-in definitions parse");
        registry
    }
}

impl SignalTypeRegistry {
    /// Load definitions, one per line. Blank lines and `#` comments are
    /// ignored. Later definitions override earlier ones with the same
    /// name, which is how config overrides schematic metadata.
    pub fn load_definitions(&mut self, text: &str) -> Result<()> {
        if text.len() > 64 * 1024 {
            return Err(err("signal type definitions too large".to_owned()));
        }
        // Atomic: parse everything first; on error nothing applies.
        let mut parsed = Vec::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if parsed.len() >= 1024 {
                return Err(err("too many signal type definitions".to_owned()));
            }
            parsed.push(SignalType::parse(line)?);
        }
        for ty in parsed {
            self.types.insert(ty.name.clone(), ty);
        }
        Ok(())
    }

    /// Load definitions from a config file. A missing file is not an
    /// error: the registry keeps whatever it already has.
    pub fn load_config_file(&mut self, path: &std::path::Path) -> Result<()> {
        if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) > 64 * 1024 {
            return Err(err(format!(
                "signal type config {} too large",
                path.display()
            )));
        }
        match std::fs::read_to_string(path) {
            Ok(text) => self.load_definitions(&text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(err(format!("reading {}: {e}", path.display()))),
        }
    }

    /// Merge another registry over this one, by name.
    pub fn merge(&mut self, other: &SignalTypeRegistry) {
        for (name, ty) in &other.types {
            self.types.insert(name.clone(), ty.clone());
        }
    }

    pub fn get(&self, name: &str) -> Option<&SignalType> {
        self.types.get(name)
    }

    /// All definitions in config syntax, for embedding in schematic
    /// metadata.
    pub fn to_definitions(&self) -> String {
        self.types
            .values()
            .map(|ty| ty.to_definition())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A port marker annotation from a sign: `in:<name>:<type>` or
/// `out:<name>:<type>`. The type name may be omitted (`in:<name>`),
/// meaning `Analog`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortMarker {
    pub is_input: bool,
    pub name: String,
    pub type_name: String,
}

impl PortMarker {
    pub fn parse(line: &str) -> Option<PortMarker> {
        let line = line.trim();
        let (is_input, rest) = match line.strip_prefix("in:") {
            Some(rest) => (true, rest),
            None => (false, line.strip_prefix("out:")?),
        };
        let mut parts = rest.split(':');
        let name = parts.next()?.trim();
        if name.is_empty()
            || name.len() > 64
            || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return None;
        }
        let type_name = match parts.next() {
            Some(type_name) => type_name.trim(),
            None => "Analog",
        };
        if parts.next().is_some()
            || type_name.is_empty()
            || type_name.len() > 64
            || !type_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return None;
        }
        Some(PortMarker {
            is_input,
            name: name.to_owned(),
            type_name: type_name.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_partitions() {
        let bool_ty = SignalType::parse("Bool := [0] | [1:15]").unwrap();
        assert!(bool_ty.equivalent(1, 15));
        assert!(!bool_ty.equivalent(0, 1));
        assert!(!bool_ty.has_empty());

        let num = SignalType::parse("4NumSys := [0:3] | [4:7] | [8:11] | [12:15]").unwrap();
        assert_eq!(num.group_of(5), 1);
        assert_eq!(num.groups.len(), 4);

        let maybe = SignalType::parse("Maybe := Empty | [0] | [1:15]").unwrap();
        assert!(maybe.has_empty());
    }

    #[test]
    fn rejects_bad_partitions() {
        assert!(SignalType::parse("Bad := [0] | [2:15]").is_err()); // gap
        assert!(SignalType::parse("Bad := [0:7] | [7:15]").is_err()); // overlap
        assert!(SignalType::parse("Bad := [0:16]").is_err()); // out of range
        assert!(SignalType::parse("Bad = [0:15]").is_err()); // no :=
    }

    #[test]
    fn config_overrides_embedded_definitions() {
        let mut registry = SignalTypeRegistry::default();
        // Schematic metadata first, then config: config wins by name.
        registry
            .load_definitions("Bool := [0] | [15] | [1:14]\n4NumSys := [0:3] | [4:7] | [8:11] | [12:15] # comment")
            .unwrap();
        assert!(!registry.get("Bool").unwrap().equivalent(1, 15));
        registry.load_definitions("Bool := [0] | [1:15]").unwrap();
        assert!(registry.get("Bool").unwrap().equivalent(1, 15));
        assert!(registry.get("4NumSys").is_some());
        assert!(registry.get("Analog").is_some());
    }

    #[test]
    fn input_table_check_refines_groups() {
        let bool_ty = SignalType::parse("Bool := [0] | [1:15]").unwrap();
        let threshold: [u8; 16] = core::array::from_fn(|x| if x > 10 { 15 } else { 0 });
        let refined = bool_ty.check_input_table(&threshold).unwrap_err();
        // [1:15] splits into [1..=10] and [11..=15].
        assert_eq!(refined.groups.len(), 3);
        assert!(refined.check_input_table(&threshold).is_ok());

        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let analog = SignalTypeRegistry::default();
        assert!(analog
            .get("Analog")
            .unwrap()
            .check_input_table(&identity)
            .is_ok());
    }

    #[test]
    fn port_markers_parse() {
        assert_eq!(
            PortMarker::parse("in:a:Bool"),
            Some(PortMarker {
                is_input: true,
                name: "a".to_owned(),
                type_name: "Bool".to_owned(),
            })
        );
        assert_eq!(
            PortMarker::parse("out:y:4NumSys").unwrap().type_name,
            "4NumSys"
        );
        assert_eq!(PortMarker::parse("in:clk").unwrap().type_name, "Analog");
        assert_eq!(PortMarker::parse("hello"), None);
        assert_eq!(PortMarker::parse("in::Bool"), None);
    }

    #[test]
    fn definitions_round_trip() {
        let mut registry = SignalTypeRegistry::default();
        registry
            .load_definitions("Maybe := Empty | [0] | [1:15]")
            .unwrap();
        let text = registry.to_definitions();
        let mut reloaded = SignalTypeRegistry::default();
        reloaded.load_definitions(&text).unwrap();
        assert_eq!(reloaded.get("Maybe"), registry.get("Maybe"));
        assert_eq!(reloaded.get("Bool"), registry.get("Bool"));
    }
    #[test]
    fn load_definitions_is_atomic() {
        let mut registry = SignalTypeRegistry::default();
        // A bad line must not leave earlier definitions applied.
        assert!(registry
            .load_definitions("New := [0] | [1:15]\nBad := [0] | [2:15]")
            .is_err());
        assert!(registry.get("New").is_none());
    }
    #[test]
    fn random_malformed_definitions_never_panic() {
        let fragments = [
            "Bool",
            ":=",
            "[0]",
            "|",
            "[1:15]",
            "Empty",
            "[99:100]",
            "in:a:Bool",
            "out:",
            "::::",
            "[a:b]",
            "4NumSys",
            "\n",
            " ",
            "[0:3]",
            "]",
            "[",
            "VeryLongName0123456789",
        ];
        let mut state = 0x0fed_cba9_8765_4321u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let len = (next() % 16) as usize;
            let mut src = String::new();
            for _ in 0..len {
                src.push_str(fragments[(next() as usize) % fragments.len()]);
            }
            let _ = SignalType::parse(&src);
            let mut registry = SignalTypeRegistry::default();
            let _ = registry.load_definitions(&src);
            let _ = PortMarker::parse(&src);
        }
    }
}
