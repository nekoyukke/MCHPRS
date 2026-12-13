//! This implements Sponge Schematic Specification ver. 2
//! https://github.com/SpongePowered/Schematic-Specification/blob/master/versions/schematic-2.md

use anyhow::{bail, Context, Result};
use itertools::Itertools;
use mchprs_blocks::block_entities::{BlockEntity, SignBlockEntityText};
use mchprs_blocks::blocks::Block;
use mchprs_blocks::BlockPos;
use mchprs_world::storage::PalettedBitBuffer;
use mchprs_world::{World, MC_DATA_VERSION};
use regex::Regex;
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::fs::{self, File};
use std::path::Path;
use std::sync::LazyLock;

#[derive(Clone, Debug)]
pub struct WorldEditClipboard {
    pub offset_x: i32,
    pub offset_y: i32,
    pub offset_z: i32,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub data: PalettedBitBuffer,
    pub block_entities: FxHashMap<BlockPos, BlockEntity>,
    /// Signal type definitions for Redpiler port markers, in the config
    /// syntax of `mchprs_redpiler::signal_type`, embedded in schematic
    /// metadata (`RedpilerTypes`) so they travel with the schematic.
    /// Port markers themselves live on signs (`in:<name>:<type>` /
    /// `out:<name>:<type>`), which survive tools that strip metadata.
    pub redpiler_types: Option<String>,
}

impl WorldEditClipboard {
    /// Port marker lines from sign block entities, with their positions
    /// relative to the clipboard origin. Lines look like `in:a:Bool` or
    /// `out:y:4NumSys`; parsing and type checking is up to the caller.
    pub fn port_markers(&self) -> Vec<(BlockPos, String)> {
        let mut markers = Vec::new();
        for (pos, block_entity) in &self.block_entities {
            let BlockEntity::Sign(sign) = block_entity else {
                continue;
            };
            for text in [&sign.front_text, &sign.back_text] {
                for line in sign_lines(text) {
                    let line = line.trim();
                    if line.starts_with("in:") || line.starts_with("out:") {
                        markers.push((*pos, line.to_owned()));
                    }
                }
            }
        }
        markers.sort_by_key(|(pos, _)| (pos.x, pos.y, pos.z));
        markers
    }
}

fn sign_lines(encoded: &[u8]) -> Vec<String> {
    let nbt::Value::Compound(compound) = SignBlockEntityText::decode(encoded) else {
        return Vec::new();
    };
    let Some(nbt::Value::List(messages)) = compound.get("messages") else {
        return Vec::new();
    };
    messages
        .iter()
        .filter_map(|message| match message {
            nbt::Value::Compound(message) => match message.get("text") {
                Some(nbt::Value::String(text)) => Some(text.clone()),
                _ => None,
            },
            nbt::Value::String(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

pub fn create_clipboard<W: World>(
    world: &mut W,
    origin: BlockPos,
    first_pos: BlockPos,
    second_pos: BlockPos,
) -> WorldEditClipboard {
    let start_pos = first_pos.min(second_pos);
    let end_pos = first_pos.max(second_pos);
    let size_x = (end_pos.x - start_pos.x) as u32 + 1;
    let size_y = (end_pos.y - start_pos.y) as u32 + 1;
    let size_z = (end_pos.z - start_pos.z) as u32 + 1;
    let offset = origin - start_pos;
    let mut cb = WorldEditClipboard {
        offset_x: offset.x,
        offset_y: offset.y,
        offset_z: offset.z,
        size_x,
        size_y,
        size_z,
        data: PalettedBitBuffer::new((size_x * size_y * size_z) as usize, 9),
        block_entities: FxHashMap::default(),
        redpiler_types: None,
    };
    let mut i = 0;
    for y in start_pos.y..=end_pos.y {
        for z in start_pos.z..=end_pos.z {
            for x in start_pos.x..=end_pos.x {
                let pos = BlockPos::new(x, y, z);
                let id = world.get_block_raw(pos);
                let block = world.get_block(BlockPos::new(x, y, z));
                if block.has_block_entity()
                    && let Some(block_entity) = world.get_block_entity(pos)
                {
                    cb.block_entities
                        .insert(pos - start_pos, block_entity.clone());
                }
                cb.data.set_entry(i, id);
                i += 1;
            }
        }
    }
    cb
}

pub fn paste_clipboard<W: World>(
    world: &mut W,
    cb: &WorldEditClipboard,
    pos: BlockPos,
    ignore_air: bool,
) {
    let offset_x = pos.x - cb.offset_x;
    let offset_y = pos.y - cb.offset_y;
    let offset_z = pos.z - cb.offset_z;
    let mut i = 0;
    // This can be made better, but right now it's not D:
    let x_range = offset_x..offset_x + cb.size_x as i32;
    let y_range = offset_y..offset_y + cb.size_y as i32;
    let z_range = offset_z..offset_z + cb.size_z as i32;

    let entries = cb.data.entries();
    // I have no clue if these clones are going to cost anything noticeable.
    'top_loop: for y in y_range {
        for z in z_range.clone() {
            for x in x_range.clone() {
                if i >= entries {
                    break 'top_loop;
                }
                let entry = cb.data.get_entry(i);
                i += 1;
                if ignore_air && entry == 0 {
                    continue;
                }
                world.set_block_raw(BlockPos::new(x, y, z), entry);
            }
        }
    }

    // Send block changes before we send block entity data, otherwise it'll be ignored
    world.flush_block_changes();

    for (pos, block_entity) in &cb.block_entities {
        let new_pos = BlockPos {
            x: pos.x + offset_x,
            y: pos.y + offset_y,
            z: pos.z + offset_z,
        };
        world.set_block_entity(new_pos, block_entity.clone());
    }
}

macro_rules! nbt_as {
    // I'm not sure if path is the right type here.
    // It works though!
    ($e:expr, $p:path) => {
        match $e {
            $p(val) => val,
            _ => bail!(concat!("Could not parse nbt value as ", stringify!($p))),
        }
    };
}

fn parse_block(str: &str) -> Option<Block> {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:minecraft:)?([a-z_]+)(?:\[([a-z=,0-9]+)\])?").unwrap());
    let captures = RE.captures(str)?;
    let mut block_name = captures.get(1)?.as_str().to_owned();
    if !block_name.contains(':') {
        block_name.insert_str(0, "minecraft:");
    }
    let mut block = Block::from_name(&block_name).unwrap_or(Block::Air);
    if let Some(properties_match) = captures.get(2) {
        let properties = properties_match
            .as_str()
            .split(&[',', '='][..])
            .tuples()
            .collect();
        block.set_properties(properties);
    }
    Some(block)
}

/// Upper bounds for untrusted schematic input. A plot is
/// 512x384x512, so anything larger cannot be pasted anyway.
const MAX_SCHEMATIC_VOLUME: u64 = 512 * 384 * 512;
const MAX_SCHEMATIC_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Cap on decompressed NBT. The compressed cap alone does not
/// bound memory: a small gzip of zeros expands ~1000x, and the
/// volume/palette caps only run after the NBT tree exists.
const MAX_SCHEMATIC_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
const MAX_REDPLIER_TYPES_BYTES: usize = 64 * 1024;

pub fn load_schematic(path: &Path) -> Result<WorldEditClipboard> {
    if fs::metadata(path)?.len() > MAX_SCHEMATIC_FILE_BYTES {
        bail!("schematic file too large");
    }
    let file = File::open(path)?;
    let mut decompressed = Vec::new();
    {
        use std::io::Read;
        let mut decoder =
            flate2::read::GzDecoder::new(file).take(MAX_SCHEMATIC_DECOMPRESSED_BYTES + 1);
        decoder.read_to_end(&mut decompressed)?;
    }
    if decompressed.len() as u64 > MAX_SCHEMATIC_DECOMPRESSED_BYTES {
        bail!("schematic decompressed size too large");
    }
    let nbt = nbt::Blob::from_reader(&mut std::io::Cursor::new(decompressed))?;

    let root = if nbt.content.contains_key("Schematic") {
        nbt_as!(&nbt["Schematic"], nbt::Value::Compound)
    } else {
        &nbt.content
    };

    let version = *nbt_as!(
        root.get("Version").context("missing Version")?,
        nbt::Value::Int
    );
    match version {
        2 | 3 => load_schematic_sponge(root, version),
        _ => bail!("unknown schematic version: {}", version),
    }
}

fn read_block_container(
    nbt: &nbt::Map<String, nbt::Value>,
    version: i32,
    size_x: u32,
    size_y: u32,
    size_z: u32,
) -> Result<(PalettedBitBuffer, FxHashMap<BlockPos, BlockEntity>)> {
    use nbt::Value;

    let nbt_palette = nbt_as!(
        nbt.get("Palette").context("missing Palette")?,
        Value::Compound
    );
    if nbt_palette.len() > 100_000 {
        bail!("schematic palette too large");
    }
    let mut palette: FxHashMap<u32, u32> = FxHashMap::default();
    for (k, v) in nbt_palette {
        let id = *nbt_as!(v, Value::Int);
        if id < 0 {
            bail!("negative palette id");
        }
        let block = parse_block(k).with_context(|| format!("error parsing block: {}", k))?;
        palette.insert(id as u32, block.get_id());
    }

    let data_name = match version {
        2 => "BlockData",
        3 => "Data",
        _ => bail!("unknown schematic version: {}", version),
    };
    let blocks: Vec<u8> = nbt_as!(
        nbt.get(data_name).context("missing block data")?,
        Value::ByteArray
    )
    .iter()
    .map(|b| *b as u8)
    .collect();
    let volume = size_x as u64 * size_y as u64 * size_z as u64;
    if blocks.len() as u64 > volume.saturating_mul(5) {
        bail!("schematic block data too large");
    }

    let mut data = PalettedBitBuffer::new(volume as usize, 9);
    let mut i = 0usize;
    for y_offset in (0..size_y).map(|y| y * size_z * size_x) {
        for z_offset in (0..size_z).map(|z| z * size_x) {
            for x in 0..size_x {
                let mut blockstate_id = 0u32;
                // Max varint length is 5
                for varint_len in 0..=5 {
                    let byte = *blocks.get(i).context("truncated block data")?;
                    blockstate_id |= ((byte & 127) as u32) << (varint_len * 7);
                    i += 1;
                    if (byte & 128) != 128 {
                        break;
                    }
                    if varint_len == 5 {
                        bail!("block data varint too long");
                    }
                }
                let entry = *palette
                    .get(&blockstate_id)
                    .context("unknown palette id in block data")?;
                data.set_entry((y_offset + z_offset + x) as usize, entry);
            }
        }
    }
    let block_entities = nbt_as!(
        nbt.get("BlockEntities").context("missing BlockEntities")?,
        Value::List
    );
    if block_entities.len() as u64 > volume {
        bail!("too many block entities");
    }
    let mut parsed_block_entities = FxHashMap::default();
    for block_entity in block_entities {
        let val = nbt_as!(block_entity, Value::Compound);
        let pos_array = nbt_as!(
            val.get("Pos").context("block entity missing Pos")?,
            Value::IntArray
        );
        if pos_array.len() < 3 {
            bail!("block entity Pos too short");
        }
        let pos = BlockPos {
            x: pos_array[0],
            y: pos_array[1],
            z: pos_array[2],
        };
        let id = nbt_as!(
            val.get("Id")
                .or_else(|| val.get("id"))
                .context("block entity missing Id")?,
            Value::String
        );
        let data = match version {
            2 => val,
            3 => nbt_as!(
                val.get("Data").context("block entity missing Data")?,
                Value::Compound
            ),
            _ => bail!("unknown schematic version: {}", version),
        };
        if let Some(parsed) = BlockEntity::from_nbt(id, data) {
            parsed_block_entities.insert(pos, parsed);
        }
    }

    Ok((data, parsed_block_entities))
}

fn load_schematic_sponge(
    nbt: &nbt::Map<String, nbt::Value>,
    version: i32,
) -> Result<WorldEditClipboard> {
    use nbt::Value;

    let size_x = *nbt_as!(nbt.get("Width").context("missing Width")?, Value::Short);
    let size_z = *nbt_as!(nbt.get("Length").context("missing Length")?, Value::Short);
    let size_y = *nbt_as!(nbt.get("Height").context("missing Height")?, Value::Short);
    if size_x <= 0 || size_y <= 0 || size_z <= 0 {
        bail!("schematic dimensions must be positive");
    }
    let (size_x, size_y, size_z) = (size_x as u32, size_y as u32, size_z as u32);
    if size_x as u64 * size_y as u64 * size_z as u64 > MAX_SCHEMATIC_VOLUME {
        bail!("schematic volume too large");
    }

    let (offset_x, offset_y, offset_z) = match version {
        2 => {
            // Older versions of WorldEdit put the offset in Metadata
            // These offsets are optional but if present all must be present
            // Its important to check the WEOffset first as both can be present but only the WEOffset is correct
            if let Some(metadata) = nbt.get("Metadata")
                && let metadata = nbt_as!(metadata, Value::Compound)
                && let Some(offset_x) = metadata.get("WEOffsetX")
            {
                (
                    nbt_as!(offset_x, Value::Int).saturating_neg(),
                    nbt_as!(
                        metadata.get("WEOffsetY").context("missing WEOffsetY")?,
                        Value::Int
                    )
                    .saturating_neg(),
                    nbt_as!(
                        metadata.get("WEOffsetZ").context("missing WEOffsetZ")?,
                        Value::Int
                    )
                    .saturating_neg(),
                )
            } else if let Some(offset) = nbt.get("Offset") {
                let offset_array = nbt_as!(offset, Value::IntArray);
                if offset_array.len() < 3 {
                    bail!("schematic Offset too short");
                }
                (
                    offset_array[0].saturating_neg(),
                    offset_array[1].saturating_neg(),
                    offset_array[2].saturating_neg(),
                )
            } else {
                (0, 0, 0)
            }
        }
        3 => {
            if let Some(offset_array) = nbt.get("Offset") {
                let offset_array = nbt_as!(offset_array, Value::IntArray);
                if offset_array.len() < 3 {
                    bail!("schematic Offset too short");
                }
                (
                    offset_array[0].saturating_neg(),
                    offset_array[1].saturating_neg(),
                    offset_array[2].saturating_neg(),
                )
            } else {
                (0, 0, 0)
            }
        }
        _ => bail!("unknown schematic version: {}", version),
    };

    let (data, block_entities) = read_block_container(
        match version {
            2 => nbt,
            3 => nbt_as!(
                nbt.get("Blocks").context("missing Blocks")?,
                Value::Compound
            ),
            _ => bail!("unknown schematic version: {}", version),
        },
        version,
        size_x,
        size_y,
        size_z,
    )?;
    let redpiler_types = match nbt.get("Metadata") {
        Some(nbt::Value::Compound(metadata)) => match metadata.get("RedpilerTypes") {
            Some(nbt::Value::String(types)) if types.len() <= MAX_REDPLIER_TYPES_BYTES => {
                Some(types.clone())
            }
            Some(nbt::Value::String(_)) => bail!("embedded RedpilerTypes too large"),
            _ => None,
        },
        _ => None,
    };
    Ok(WorldEditClipboard {
        size_x,
        size_y,
        size_z,
        offset_x,
        offset_y,
        offset_z,
        data,
        block_entities,
        redpiler_types,
    })
}

#[derive(Serialize)]
struct Metadata {
    #[serde(rename = "WEOffsetX")]
    offset_x: i32,
    #[serde(rename = "WEOffsetY")]
    offset_y: i32,
    #[serde(rename = "WEOffsetZ")]
    offset_z: i32,
    #[serde(rename = "RedpilerTypes", skip_serializing_if = "Option::is_none")]
    redpiler_types: Option<String>,
}

/// Used to serialize schematics in NBT. This cannot be used for deserialization because of
/// [a bug](https://github.com/PistonDevelopers/hematite_nbt/issues/45) in `hematite-nbt`.
#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct Schematic {
    width: i16,
    length: i16,
    height: i16,
    palette: nbt::Blob,
    metadata: Metadata,
    #[serde(serialize_with = "nbt::i8_array")]
    block_data: Vec<i8>,
    block_entities: Vec<nbt::Blob>,
    version: i32,
    data_version: i32,
}

pub fn save_schematic(path: &Path, clipboard: &WorldEditClipboard) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut file = File::create(path)?;
    let size_x = clipboard.size_x;
    let size_y = clipboard.size_y;
    let size_z = clipboard.size_z;
    let offset_x = -clipboard.offset_x;
    let offset_y = -clipboard.offset_y;
    let offset_z = -clipboard.offset_z;
    let blocks = &clipboard.data;

    let mut data = Vec::new();
    let mut pallette = Vec::new();
    for y_offset in (0..size_y).map(|y| y * size_z * size_x) {
        for z_offset in (0..size_z).map(|z| z * size_x) {
            for x in 0..size_x {
                let entry = blocks.get_entry((y_offset + z_offset + x) as usize);
                let block = Block::from_id(entry);

                let name = block.get_name();
                let props = block.properties();
                let full_name = if !props.is_empty() {
                    let props_strs: Vec<String> = props
                        .iter()
                        .map(|(name, val)| format!("{}={}", name, val))
                        .collect();
                    format!("{}[{}]", name, props_strs.join(","))
                } else {
                    name.to_owned()
                };
                let mut idx = if let Some(idx) = pallette.iter().position(|s| *s == full_name) {
                    idx
                } else {
                    let idx = pallette.len();
                    pallette.push(full_name);
                    idx
                };

                loop {
                    let mut temp = (idx & 0b1111_1111) as u8;
                    idx >>= 7;
                    if idx != 0 {
                        temp |= 0b1000_0000;
                    }
                    data.push(temp as i8);
                    if idx == 0 {
                        break;
                    }
                }
            }
        }
    }

    let mut encoded_pallete = nbt::Blob::new();
    for (i, entry) in pallette.iter().enumerate() {
        encoded_pallete.insert(entry, i as i32)?;
    }

    let mut block_entities = Vec::new();
    for (pos, block_entity) in &clipboard.block_entities {
        if let Some(mut blob) = block_entity.to_nbt(false) {
            let Some(id) = blob.content.remove("id") else {
                continue;
            };
            blob.insert("Id", id)?;
            blob.insert("Pos", nbt::Value::IntArray(vec![pos.x, pos.y, pos.z]))?;
            block_entities.push(blob);
        }
    }

    let metadata = Metadata {
        offset_x,
        offset_y,
        offset_z,
        redpiler_types: clipboard.redpiler_types.clone(),
    };
    let schematic = Schematic {
        width: size_x as i16,
        length: size_z as i16,
        height: size_y as i16,
        block_data: data,
        block_entities,
        palette: encoded_pallete,
        metadata,
        version: 2,
        data_version: MC_DATA_VERSION,
    };
    nbt::to_gzip_writer(&mut file, &schematic, Some("Schematic"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mchprs_blocks::block_entities::SignBlockEntity;
    use mchprs_text::TextComponent;

    #[test]
    fn redpiler_types_and_port_markers_round_trip() {
        let sign_text = SignBlockEntityText {
            messages: [
                TextComponent {
                    text: "in:a:Bool".to_owned(),
                    ..Default::default()
                },
                TextComponent {
                    text: "out:y:4NumSys".to_owned(),
                    ..Default::default()
                },
                TextComponent::default(),
                TextComponent::default(),
            ],
            ..Default::default()
        };
        let mut block_entities = FxHashMap::default();
        block_entities.insert(
            BlockPos::new(0, 0, 0),
            BlockEntity::Sign(Box::new(SignBlockEntity {
                front_text: sign_text.encode(),
                back_text: SignBlockEntityText::default().encode(),
            })),
        );
        let clipboard = WorldEditClipboard {
            offset_x: 0,
            offset_y: 0,
            offset_z: 0,
            size_x: 1,
            size_y: 1,
            size_z: 1,
            data: PalettedBitBuffer::new(1, 9),
            block_entities,
            redpiler_types: Some(
                "Bool := [0] | [1:15]\n4NumSys := [0:3] | [4:7] | [8:11] | [12:15]".to_owned(),
            ),
        };

        let path = std::env::temp_dir().join("mchprs_redpiler_types_test.schem");
        save_schematic(&path, &clipboard).unwrap();
        let loaded = load_schematic(&path).unwrap();
        assert_eq!(loaded.redpiler_types, clipboard.redpiler_types);
        let markers: Vec<String> = loaded
            .port_markers()
            .into_iter()
            .map(|(_, line)| line)
            .collect();
        assert_eq!(markers, vec!["in:a:Bool", "out:y:4NumSys"]);
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn random_malformed_schematic_never_panics() {
        // Random bytes, truncated gzip, and gzip of random bytes:
        // load must error, never panic.
        let path = std::env::temp_dir().join("mchprs_malformed_schem_test.schem");
        let mut state = 0x1357_9bdf_2468_ace0u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..2_000 {
            let len = (next() % 512) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            if round % 3 == 0 && data.len() > 2 {
                // Gzip magic so the decoder path is exercised.
                data[0] = 0x1f;
                data[1] = 0x8b;
            }
            std::fs::write(&path, &data).unwrap();
            let _ = load_schematic(&path);
        }
        let _ = std::fs::remove_file(path);
    }
}
