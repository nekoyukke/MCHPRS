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

pub fn load_schematic(path: &Path) -> Result<WorldEditClipboard> {
    let mut file = File::open(path)?;
    let nbt = nbt::Blob::from_gzip_reader(&mut file)?;

    let root = if nbt.content.contains_key("Schematic") {
        nbt_as!(&nbt["Schematic"], nbt::Value::Compound)
    } else {
        &nbt.content
    };

    let version = nbt_as!(root["Version"], nbt::Value::Int);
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

    let nbt_palette = nbt_as!(&nbt["Palette"], Value::Compound);
    let mut palette: FxHashMap<u32, u32> = FxHashMap::default();
    for (k, v) in nbt_palette {
        let id = *nbt_as!(v, Value::Int) as u32;
        let block = parse_block(k).with_context(|| format!("error parsing block: {}", k))?;
        palette.insert(id, block.get_id());
    }

    let data_name = match version {
        2 => "BlockData",
        3 => "Data",
        _ => unreachable!(),
    };
    let blocks: Vec<u8> = nbt_as!(&nbt[data_name], Value::ByteArray)
        .iter()
        .map(|b| *b as u8)
        .collect();

    let mut data = PalettedBitBuffer::new((size_x * size_y * size_z) as usize, 9);
    let mut i = 0;
    for y_offset in (0..size_y).map(|y| y * size_z * size_x) {
        for z_offset in (0..size_z).map(|z| z * size_x) {
            for x in 0..size_x {
                let mut blockstate_id = 0;
                // Max varint length is 5
                for varint_len in 0..=5 {
                    blockstate_id |= ((blocks[i] & 127) as u32) << (varint_len * 7);
                    if (blocks[i] & 128) != 128 {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                let entry = *palette.get(&blockstate_id).unwrap();
                data.set_entry((y_offset + z_offset + x) as usize, entry);
            }
        }
    }
    let block_entities = nbt_as!(&nbt["BlockEntities"], Value::List);
    let mut parsed_block_entities = FxHashMap::default();
    for block_entity in block_entities {
        let val = nbt_as!(block_entity, Value::Compound);
        let pos_array = nbt_as!(&val["Pos"], Value::IntArray);
        let pos = BlockPos {
            x: pos_array[0],
            y: pos_array[1],
            z: pos_array[2],
        };
        let id = nbt_as!(&val.get("Id").unwrap_or_else(|| &val["id"]), Value::String);
        let data = match version {
            2 => val,
            3 => nbt_as!(&val["Data"], Value::Compound),
            _ => unreachable!(),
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

    let size_x = nbt_as!(nbt["Width"], Value::Short) as u32;
    let size_z = nbt_as!(nbt["Length"], Value::Short) as u32;
    let size_y = nbt_as!(nbt["Height"], Value::Short) as u32;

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
                    -nbt_as!(offset_x, Value::Int),
                    -nbt_as!(metadata["WEOffsetY"], Value::Int),
                    -nbt_as!(metadata["WEOffsetZ"], Value::Int),
                )
            } else if let Some(offset) = nbt.get("Offset") {
                let offset_array = nbt_as!(offset, Value::IntArray);
                (-offset_array[0], -offset_array[1], -offset_array[2])
            } else {
                (0, 0, 0)
            }
        }
        3 => {
            if let Some(offset_array) = nbt.get("Offset") {
                let offset_array = nbt_as!(offset_array, Value::IntArray);
                (-offset_array[0], -offset_array[1], -offset_array[2])
            } else {
                (0, 0, 0)
            }
        }
        _ => unreachable!(),
    };

    let (data, block_entities) = read_block_container(
        match version {
            2 => nbt,
            3 => nbt_as!(&nbt["Blocks"], Value::Compound),
            _ => unreachable!(),
        },
        version,
        size_x,
        size_y,
        size_z,
    )?;
    let redpiler_types = match nbt.get("Metadata") {
        Some(nbt::Value::Compound(metadata)) => match metadata.get("RedpilerTypes") {
            Some(nbt::Value::String(types)) => Some(types.clone()),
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
    fs::create_dir_all(path.parent().unwrap())?;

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
            let id = blob
                .content
                .remove("id")
                .expect("block entity NBT has an id");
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
}
