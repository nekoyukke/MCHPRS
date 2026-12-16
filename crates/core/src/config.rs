use serde::{Deserialize, Serialize};
use std::io::Write;
use std::{fs, sync::LazyLock};
use toml_edit::{value, DocumentMut};

#[cfg(feature = "luckperms")]
use crate::permissions::PermissionsConfig;

pub static CONFIG: LazyLock<ServerConfig> = LazyLock::new(|| ServerConfig::load("Config.toml"));

trait ConfigSerializeDefault {
    fn fix_config(self, name: &str, doc: &mut DocumentMut);
}

macro_rules! impl_simple_default {
    ( $( $type:ty ),* ) => {
        $(
            impl ConfigSerializeDefault for $type {
                fn fix_config(self, name: &str, doc: &mut DocumentMut) {
                    doc.entry(name).or_insert_with(|| value(self));
                }
            }
        )*
    }
}

impl_simple_default!(String, i64, bool);

impl<T> ConfigSerializeDefault for Option<T> {
    fn fix_config(self, _: &str, _: &mut DocumentMut) {
        assert!(self.is_none(), "`Some` as default is unimplemented");
    }
}

macro_rules! gen_config {
    (
        $( $( #[$attr:meta] )? $name:ident: $type:ty = $default:expr),*
    ) => {
        #[derive(Serialize, Deserialize)]
        pub struct ServerConfig {
            $(
                $( #[$attr] )?
                pub $name: $type,
            )*
        }

        impl ServerConfig {
            fn load(config_file: &str) -> ServerConfig {
                let str = fs::read_to_string("Config.toml").unwrap_or_default();
                // A corrupt operator config must not panic the
                // server at startup; fall back to defaults.
                let mut doc = match str.parse::<DocumentMut>() {
                    Ok(doc) => doc,
                    Err(err) => {
                        eprintln!("Config.toml is invalid ({err}); using defaults");
                        DocumentMut::new()
                    }
                };
                #[cfg(not(feature = "luckperms"))]
                assert!(
                    !doc.contains_key("luckperms"),
                    "{config_file} configures LuckPerms, but this build has no LuckPerms support"
                );

                $(
                    $( #[$attr] )?
                    <$type as ConfigSerializeDefault>::fix_config($default, stringify!($name), &mut doc);
                )*

                let patched = doc.to_string();
                if str != patched {
                    match fs::OpenOptions::new().create(true).write(true).open(&config_file) {
                        Ok(mut file) => {
                            let _ = write!(file, "{}", patched);
                        }
                        Err(err) => eprintln!("could not write {config_file}: {err}"),
                    }
                }

                match toml::from_str(&patched) {
                    Ok(config) => config,
                    Err(err) => {
                        // Wrong-typed values etc.: rebuild from
                        // defaults rather than panicking.
                        eprintln!("Config.toml values are invalid ({err}); using defaults");
                        let mut doc = DocumentMut::new();
                        $(
                            $( #[$attr] )?
                            <$type as ConfigSerializeDefault>::fix_config($default, stringify!($name), &mut doc);
                        )*
                        toml::from_str(&doc.to_string())
                            .expect("default config must parse")
                    }
                }
            }
        }
    };
}

gen_config! {
    bind_address: String = "0.0.0.0:25565".to_string(),
    motd: String = "Minecraft High Performance Redstone Server".to_string(),
    chat_format: String = "<{username}> {message}".to_string(),
    max_players: i64 = 99999,
    view_distance: i64 = 8,
    whitelist: bool = false,
    schemati: bool = false,
    #[cfg(feature = "luckperms")]
    luckperms: Option<PermissionsConfig> = None,
    block_in_hitbox: bool = true,
    auto_redpiler: bool = false,
    redpiler_types_file: String = "redpiler_types.txt".to_string(),
    redpiler_lut_max_entries: i64 = 256,
    redpiler_lut_max_inputs: i64 = 8,
    redpiler_auto_cone_min_nodes: i64 = 4,
    redpiler_auto_cone_max_nodes: i64 = 1024,
    redpiler_auto_cone_max_outputs: i64 = 32,
    redpiler_profit_min_saving_per_mille: i64 = 100,
    redpiler_adder_max_combinations: i64 = 131072,
    redpiler_abstract_budget_ms: i64 = 1000,
    redpiler_profiling_enabled: bool = false,
    redpiler_profiling_hot_rate_per_1000: i64 = 500,
    redpiler_profiling_cold_rate_per_1000: i64 = 10,
    redpiler_profiling_hot_count: i64 = 0,
    redpiler_profiling_cold_count: i64 = 0,
    redpiler_profiling_top_n: i64 = 20,
    redpiler_profiling_window_ticks: i64 = 0,
    redpiler_jit_enabled: bool = false,
    redpiler_jit_window_ticks: i64 = 2000,
    redpiler_jit_hot_rate_per_1000: i64 = 500,
    redpiler_jit_max_nodes: i64 = 2048,
    redpiler_jit_segment_size: i64 = 256,
    redpiler_jit_max_segments: i64 = 8,
    redpiler_jit_density_per_mille: i64 = 500,
    redpiler_jit_min_segment_nodes: i64 = 16,
    redpiler_jit_tick_rate_per_1000: i64 = 400,
    redpiler_jit_coverage_per_mille: i64 = 600,
    redpiler_jit_min_tick_events_per_1000: i64 = 64000,
    redpiler_jit_compile_budget_ms: i64 = 2000,
    // Free-running loop pacing. `free_run_batch_ms` is the target
    // duration of one tick batch when running at high rtps; 0 keeps
    // the world-send interval (capped at 50ms). Larger batches
    // amortize flush/publish/player-update overhead but delay lamp
    // updates by up to the batch duration. Clamped to 0..=100.
    free_run_batch_ms: i64 = 0,
    // How much tick lag may accumulate before it is discarded.
    // Keeping lag lets the batch grow to the batch interval when the
    // loop is behind, instead of discarding the excess every update
    // and staying stuck with small batches whose flush overhead
    // dominates. 0 restores the old discard-excess behavior.
    // Clamped to 0..=1000.
    free_run_max_lag_ms: i64 = 100,
    velocity: Option<VelocityConfig> = None,
    autosave_interval_seconds: i64 = 0
}

#[derive(Serialize, Deserialize)]
pub struct VelocityConfig {
    pub enabled: bool,
    pub secret: String,
}
