//! Format selection and dex/type normalization helpers.

use poke_engine_doubles::dex::{parse_type, TYPE_NONE};
use showdown_core::dex::Type as ScType;
use showdown_core::format::FormatConfig;

pub const REGMB_FORMAT_ID: &str = "gen9championsvgc2026regmb";
pub const REGF_FORMAT_ID: &str = "gen9vgc2024regf";

#[inline]
pub fn to_id(s: &str) -> String {
    s.bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .map(|b| b.to_ascii_lowercase() as char)
        .collect()
}

pub fn normalize_format_id(format: &str) -> Result<(&'static str, FormatConfig), String> {
    let id = to_id(format);
    if id == REGMB_FORMAT_ID || id.contains("regmb") || id.contains("champions") {
        Ok((REGMB_FORMAT_ID, FormatConfig::champions_vgc_reg_mb()))
    } else if id == REGF_FORMAT_ID || id.contains("vgc2024regf") || id == "regf" {
        Ok((REGF_FORMAT_ID, FormatConfig::gen9_vgc_reg_f()))
    } else {
        Err(format!("unsupported battle format: {format:?}"))
    }
}

#[inline]
pub fn sc_type_to_pe(t: ScType) -> u8 {
    if t == ScType::None {
        TYPE_NONE
    } else {
        parse_type(t.as_str())
    }
}

const ALL_SC_TYPES: [ScType; 19] = [
    ScType::Normal,
    ScType::Fighting,
    ScType::Flying,
    ScType::Poison,
    ScType::Ground,
    ScType::Rock,
    ScType::Bug,
    ScType::Ghost,
    ScType::Steel,
    ScType::Fire,
    ScType::Water,
    ScType::Grass,
    ScType::Electric,
    ScType::Psychic,
    ScType::Ice,
    ScType::Dragon,
    ScType::Dark,
    ScType::Fairy,
    ScType::Stellar,
];

/// Remap `showdown_core`'s Stellar-boosted Type bitmask into `poke-engine-doubles` Type bit positions.
#[inline]
pub fn remap_stellar_mask(sc_mask: u32) -> u32 {
    if sc_mask == 0 {
        return 0;
    }
    let mut out = 0u32;
    for t in ALL_SC_TYPES {
        let bit = 1u32 << (t as u32);
        if (sc_mask & bit) != 0 {
            let pe_t = sc_type_to_pe(t);
            if pe_t < 18 {
                out |= 1u32 << pe_t;
            }
        }
    }
    out
}
