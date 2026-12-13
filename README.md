# MCHPRS fork — Redpiler 部品抽象化 (component abstraction)

> これは [MCHPR/MCHPRS](https://github.com/MCHPR/MCHPRS) の fork で、
> Redpiler に「部品の形ではなく振る舞いで同一視して LUT 等に置換する」
> 抽象化を追加する実験プロジェクトです。元の README は下にそのまま残してあります。
>
> This is a fork of MCHPRS experimenting with semantic component abstraction
> in Redpiler: replacing subcircuits by lookup tables / formulas based on
> their behavior, not their exact shape. The original README follows below.

## なぜ

Redpiler の最適化は部品グラフの局所整理が中心で、形が少し変わると
畳み込みが死にます。例えば旧 AnalogRepeaters パスは完全形のアナログ
リピーター（リピーター15個・距離0〜14）しか畳めず、1個欠けたり
分岐タップがあると全部残りました（不正確として削除済み）。

この fork では、1入力の部品は信号強度16通りしかないことを使い、
振る舞いを16エントリ表にして置換します。一部欠け・分岐込みで畳めます。

## 実装済み

- **AnalogLut1**：1入力16エントリ・遅延1rtの LUT ノード。
  リピーター層を振る舞いで畳む抽象化パス（`analog-lut`、optimize 有効時）。
  短パルス延長・ノッチ吸収・過渡貢献まで仮想リピーター群で再現。
  出力強度は丸めず正確に保持。
- **AnalogLut2 / AnalogFormula**：2入力 LUT（256エントリ）と式フィット。
  `min(a+b,15)`、`max(a-b,0)`、min/max、bitwise 論理演算、比較など10種を
  256通り全一致で判定し、合えば式評価、合わなければ表。
  同一シンクへ入る LUT1 ペアの合併パス付き。
- **型分割（signal types）**：信号強度0〜15の分割として型を定義。
  例 `Bool := [0] | [1:15]`、`4NumSys := [0:3] | [4:7] | [8:11] | [12:15]`。
  `Any`（任意の値）と `Empty`（値が存在しない）を区別。
  設定ファイル読み込み、schematic Metadata への型定義埋め込み
  （設定ファイルで上書き可）、看板マーカー `in:<名前>:<型>` / `out:<名前>:<型>`。
- **LoopMemory**：delay-1 リピーター環／一様変換のコンパレータ環／
  奇数トーチの NOT 入り環（周期2倍）を検出し、タップを読み取りポート化。
  tick 世代から遅延評価し、ラン境界でのみ起床。外部書き込み入力は
  書き込みポートになり、共有テープへ次 tick 有効で書く。書き込みモードは
  Or（max併合）/ Set（15強制）/ Clear（0強制・遮断）/ Analog（正確な強度）/
  Subtract（減算、15で消去）で、競合は Clear > Set > Analog > Subtract > Or。
  コンパレータ環は変換 h の冪を表化して周回ごとの減衰等も遅延評価する。

## 制限・残課題

- tick 優先順位は depower(Higher)/power(High) を分け、閾値通知
  バッチごとにスケジューラエントリを持つので、同一優先順位の競合が
  途中出力をサンプルする順序も保存される。サンプリングLUTと
  ループ読み取り起床の同一tick順序は近似。
  畳んだブロック状態は復元されない（既存 optimize の警告範囲内）。
- 等価性の基準は Redpiler の意味論（バニラではない）。
- マーカー区切りのコンパレータ・コーンは全列挙して式/表 LUT 化できる
  （リピーター/トーチ入りコーン、内部多枝が同一出力へ合流する
  コーンは対象外）。RIL dump はポート注釈と型定義も往復する。
- ループメモリ：偶数トーチの環と外部書き込みのある反転環は畳まない。
  コンパレータ環は一様変換のみ。Analog 正確書き込みはモードとして
  提供するが回路形からの検出は未対応。同一tick内の過渡観測順序は近似。
- n層はステージ・パイプラインとして1ノードに合成できる（`delay: n`、
  表は f_n∘…∘f_1）。depower/power は別優先順位エントリで発火する。

## テスト

```shell
cargo test -p mchprs_redpiler -p mchprs_schematic
cargo run -p rilc -- test crates/redpiler/ril_tests
```

---

# Minecraft High-Performance Redstone Server

[![Build Status](https://github.com/MCHPR/MCHPRS/actions/workflows/build.yml/badge.svg)](https://github.com/MCHPR/MCHPRS/actions/workflows/build.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Discord Banner 2](https://discordapp.com/api/guilds/724072903083163679/widget.png)](https://discord.com/invite/svK9JU7)

A Minecraft 1.20.4 creative server built for redstone. Each 512x512 plot runs on a separate thread, allowing for less lag, more concurrency, and many awesome extra features!

MCHPRS is very different from traditional servers. Because this server is tailored to the use of computational redstone, many things that are a part of Vanilla Minecraft servers don't exist here. That being said, MCHPRS comes with many of its own unique features.

MCHPRS has made it possible to run programs such as [a limited form of Minecraft](https://www.youtube.com/watch?v=-BP7DhHTU-I) on CPUs in Minecraft. To accomplish these speeds, we created [Redpiler](docs/Redpiler.md), the "Redstone Compiler".

## Table of Contents

- [Table of Contents](#table-of-contents)
- [Building](#building)
    - [Features](#features)
- [Configuration](#configuration)
    - [LuckPerms](#luckperms)
- [Usage](#usage)
    - [General Commands](#general-commands)
    - [Plot Ownership](#plot-ownership)
    - [Worldedit](#worldedit)
    - [Redpiler](#redpiler)
- [Acknowledgments](#acknowledgments)
- [Contributing](#contributing)
- [License](#license)

## Building

If the Rust compiler is not already installed, you can find out how [on their official website](https://www.rust-lang.org/tools/install).

```shell
git clone https://github.com/MCHPR/MCHPRS.git
cd MCHPRS
cargo build --release
```

Once complete, the optimized executable will be located at `./target/release/mchprs` or `./target/release/mchprs.exe` depending on your operating system.

`cargo run --release -p mchprs_world_exporter -- world <saves>` writes the plots of `world` as a new Minecraft save in the directory `<saves>`.

### Features

| Feature | Default | Adds |
| --- | --- | --- |
| `luckperms` | Yes | [LuckPerms](#luckperms) permissions |

Enable a feature with `--features <name>`, or leave out the default ones with `--no-default-features`.

## Configuration

MCHPRS will generate a `Config.toml` file in the current working directory when starting the server if it does not exist.

The following options are available at the toplevel (under no header):
| Field | Description | Default |
| --- | --- |--- |
| `bind_address` | Bind address and port | `0.0.0.0:25565` |
| `motd` | Message of the day | `"Minecraft High Performance Redstone Server"` |
| `chat_format` | How to format chat message interpolating `username` and `message` with curly braces | `<{username}> {message}` |
| `max_players` | Maximum number of simultaneous players | `99999` |
| `view_distance` | Maximal distance (in chunks) between players and loaded chunks | `8` |
| `whitelist` | Whether or not the whitelist (in `whitelist.json`) should be enabled | `false` |
| `schemati` | Mimic the verification and directory layout used by the Open Redstone Engineers [Schemati plugin](https://github.com/OpenRedstoneEngineers/Schemati) | `false` |
| `block_in_hitbox` | Allow placing blocks inside of players (hitbox logic is simplified) | `true` |
| `auto_redpiler` | Use redpiler automatically | `false` |
| `autosave_interval_seconds` | Time between plot autosaves (in seconds) | `0` (disabled) |

To change the plot size edit the constants defined in [plot/mod.rs](./crates/core/src/plot/mod.rs).

### Velocity

MCHPRS has no support for player authentication on its own, but supports Velocity modern ip-forwarding.

To use [Velocity](https://papermc.io/software/velocity) ip-forwarding, you must have a Velocity proxy set up and configured. Make sure `player-info-forwarding-mode` is set to `modern` in your Velocity config. Then, append this to your `Config.toml`:

```toml
[velocity]
enabled = true
# This is the secret contained within `forwarding-secret-file` from your velocity config,
# NOT the path to the file.
secret = "<secret>"
```

### LuckPerms

MCHPRS has basic support for LuckPerms with MySQL or MariaDB remote database storage. This implementation has no commands or interface and would have to be managed through LuckPerms running on a proxy (`/lpb`) or other server (`/lp`)

Requires the [`luckperms` feature](#features).

To use LuckPerms, append this to your `Config.toml`:

```toml
[luckperms]
# Define the address for the database.
host = "localhost"
# The name of the database the LuckPerms data is in.
db_name = "minecraft"
# Credentials for the database.
username = "minecraft"
password = "minecraft"
# The name of the server, used for server specific permissions.
# See: https://luckperms.net/wiki/Context
server_context = "global"
```

## Usage

### General Commands
| Command                     | Alias           | Description                                                                                                                                                           |
|-----------------------------|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `/rtps [rtps\|unlimited]`   | None            | Set redstone ticks/s (fractional or `unlimited`). Default: 10. There are two game ticks per redstone tick.                                                            |
| `/radvance <ticks>`         | `/radv`         | Advances the plot by `<ticks>` redstone ticks.                                                                                                                        |
| `/teleport <player>`        | `/tp`           | Teleports you to `<player>`.                                                                                                                                          |
| `/teleport <x> <y> <z>`     | `/tp`           | Teleports you to `<x> <y> <z>`. Supports relative coordinates. Floats can be expressed as described [here](https://doc.rust-lang.org/std/primitive.f64.html#grammar). |
| `/speed <speed>`            | None            | Sets your flyspeed.                                                                                                                                                   |
| `/gamemode <mode>`          | `/gmc`, `/gmsp` | Sets your gamemode.                                                                                                                                                   |
| `/container <type> <power>` | None            | Gives you a container (e.g. barrel) which outputs a specified amount of power when used with a comparator.                                                            |
| `/worldsendrate [hertz]`    | `/wsr`          | World updates/s (0-1000, fractional; 0 disables periodic sends). Default: 60.                                                                                         |
| `/toggleautorp`             | None            | Toggles automatic redpiler compilation.                                                                                                                               |
| `/stop`                     | None            | Stops the server.                                                                                                                                                     |

### Plot Ownership
The plot ownership system in MCHPRS is very incomplete.
These are the commands that are currently implemented:
| Command | Alias | Description |
| --- | --- |--- |
| `/plot info` | `/p i` | Gets the owner of the plot you are in. |
| `/plot claim` | `/p c` | Claims the plot you are in if it is not already claimed. |
| `/plot auto` | `/p a` | Automatically finds an unclaimed plot and claims. |
| `/plot middle` | None | Teleports you to the center of the plot you are in. |
| `/plot visit <player> [index]` | `/p v` | Teleports you to a player's plot. |
| `/plot tp <x> <z>` | None | Teleports you to the plot at `<x> <z>`. Supports relative coordinates. |
| `/plot lock` | None | Locks the player into the plot so moving outside of the plot bounds does not transfer you to other plots. |
| `/plot unlock` | None | Reverses the locking done by `/plot lock`. |
| `/plot select` | `/p sel` | Uses WorldEdit to select the entire plot. |

### Worldedit
MCHPRS provides its own implementation of [WorldEdit](https://github.com/EngineHub/WorldEdit). Visit their [documentation](https://worldedit.enginehub.org/en/latest/commands/) for more information.
These are the commands that are currently implemented:
| Command | Alias | Description |
| --- | --- | --- |
| `/up` | `/u` | Go upwards some distance |
| `/ascend` | `/asc` | Go up a floor |
| `/descend` | `/desc` | Go down a floor |
| `//pos1` | `//1` | Set position 1 |
| `//pos2` | `//2` | Set position 2 |
| `//hpos1` | `//h1` | Set position 1 to targeted block |
| `//hpos2` | `//h2` | Set position 2 to targeted block |
| `//sel` | None | Clears your worldedit first and second positions. |
| `//set` | None | Sets all the blocks in the region |
| `//replace` | None | Replace all blocks in a selection with another |
| `//copy` | `//c` | Copy the selection to the clipboard |
| `//cut` | `//x` | Cut the selection to the clipboard |
| `//paste` | `//v` | Paste the clipboard's contents (`-a` to ignore air, `-u` to also update) |
| `//undo` | None | Undoes the last action (from history) |
| `//redo` | None | Redoes the last action (from history) |
| `//rstack` | `//rs` | Stack with more options, Refer to [RedstoneTools](https://github.com/paulikauro/RedstoneTools) |
| `//stack` | `//s` | Repeat the contents of the selection |
| `//move` | None | Move the contents of the selection |
| `//count` | None | Counts the number of blocks matching a mask |
| `//load` | None | Loads a schematic from the `./schems/` folder. Make sure the schematic in the Sponge format if there are any issues. |
| `//save` | None | Save a schematic to the `./schems/` folder. |
| `//expand` | `//e` | Expand the selection area |
| `//contract` | None | Contract the selection area |
| `//shift` | None | Shift the selection area |
| `//flip` | `//f` | Flip the contents of the clipboard across the origin |
| `//rotate` | `//r` | Rotate the contents of the clipboard |
| `//update` | None | Updates all blocks in the selection (`-p` to update the entire plot) |
| `//help` | None | Displays help for WorldEdit commands |

### Redpiler

MCHPRS provides Redpiler, the redstone compiler. This allows redstone simulation much faster than otherwise possible.
While redpiler is running, all redstone connections are pre-computed, thus interaction with the world is limited in this state.
Placing or breaking blocks while redpiler is running will cause a reset and disable redpiler.

| Command             | Alias   | Description                                                                               |
|---------------------|---------|-------------------------------------------------------------------------------------------|
| `/redpiler compile` | `/rp c` | Manually starts redpiler compilation. There are several flags available, described below. |
| `/redpiler reset`   | `/rp r` | Stops redpiler.                                                                           |

| Flag                     | Short | Description                                                                                                                                                                                                             |
|--------------------------|-------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--optimize`             | `-o`  | Enable redpiler optimizations. WARNING: This can, and will, break the state of your build. Use backups when using this flag.                                                                                            |
| `--io-only`              | `-i`  | Only send blocks updates of relevant input/output blocks. This includes trapdoors, lamps, note blocks, buttons, levers, and pressure plates. Using this flag can significantly reduce lag and improve simulation speed. |
| `--wire-dot-out`         | `-d`  | Consider wires in the dot shape as an output block for `-i`. Useful, for example, for color displays.                                                                                                                   |
| `--illegal-states-out`   | `-l`  | Consider wires in so-called "illegal" states as an output block for `-i`. Useful, for example, for sprite displays.                                                                                                     |
| `--wire-cross-out`       | `-c`  | Consider a redstone cross to be an output block (for sprite screens without illegal wire states)                                                                                                                        |
| `--update`               | `-u`  | Update all blocks after redpiler resets.                                                                                                                                                                                |
| `--export-dot`           | None  | Create a graphvis dot file of backend graph. Used for debugging/development.                                                                                                                                            |
| `--print-after-all`      | None  | Print out the RIL circuit after every redpiler pass. Used for debugging/development.                                                                                                                                    |
| `--print-before-backend` | None  | Print out the RIL circuit before starting backend compilation. Used for debugging/development.                                                                                                                          |

## Acknowledgments
- [@AL1L](https://github.com/AL1L) for his contributions to worldedit and other various features.
- [@DavidGarland](https://github.com/DavidGarland) for a faster and overall better implementation of `get_entry` in the in-memory storage. This simple function runs 30% of the runtime for redstone.

## Contributing
Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License
[MIT](https://choosealicense.com/licenses/mit/)
