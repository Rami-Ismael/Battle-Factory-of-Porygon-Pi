//! Showdown team paste parser and validator (`Teams.import` + `TeamValidator` normalization).

use crate::dex_util::to_id;
use showdown_core::dex::{Dex, Gender, ItemId, ModId, MoveId, NatureId, Stat, Type};
use showdown_core::format::{FormatConfig, SetConfig};

/// Parsed set from a Showdown team paste (normalizing paste-level Mega formes to base species).
#[derive(Clone, Debug)]
pub struct ParsedSet {
    pub set: SetConfig,
}

/// Public Open Team Sheet information visible to the opponent for one team slot.
#[derive(Copy, Clone, Debug)]
pub struct OtsSet {
    pub species: showdown_core::dex::SpeciesId,
    pub item: ItemId,
    pub ability: showdown_core::dex::AbilityId,
    pub moves: [MoveId; 4],
    pub move_count: u8,
    pub nature: NatureId,
    pub level: u8,
    pub tera_type: Type,
}

impl ParsedSet {
    /// Extract only publicly visible Open Team Sheet fields for the opponent's partial view.
    ///
    /// Champions Reg M-B shows Nature on open team sheets; Gen 9 Reg F hides Nature.
    pub fn ots_set(&self, format: &FormatConfig) -> OtsSet {
        OtsSet {
            species: self.set.species,
            item: self.set.item,
            ability: self.set.ability,
            moves: self.set.moves,
            move_count: self.set.move_count,
            nature: if format.mod_id == ModId::Champions {
                self.set.nature
            } else {
                NatureId(0)
            },
            level: if format.adjust_level > 0 {
                format.adjust_level
            } else {
                self.set.level
            },
            tera_type: self.set.tera_type,
        }
    }
}

fn stat_index(name: &str) -> Option<usize> {
    match to_id(name).as_str() {
        "hp" => Some(Stat::Hp as usize),
        "atk" | "attack" => Some(Stat::Atk as usize),
        "def" | "defense" => Some(Stat::Def as usize),
        "spa" | "spatk" | "specialattack" => Some(Stat::Spa as usize),
        "spd" | "spdef" | "specialdefense" => Some(Stat::Spd as usize),
        "spe" | "speed" => Some(Stat::Spe as usize),
        _ => None,
    }
}

fn parse_stat_line(line: &str, out: &mut [u8; 6], max_val: u16) -> Result<(), String> {
    for part in line.split('/') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut it = trimmed.split_whitespace();
        let val_str = it
            .next()
            .ok_or_else(|| format!("missing stat value in {trimmed:?}"))?;
        let stat_str = it
            .next()
            .ok_or_else(|| format!("missing stat label in {trimmed:?}"))?;
        let val: u16 = val_str
            .parse()
            .map_err(|_| format!("invalid stat value {val_str:?}"))?;
        if val > max_val {
            return Err(format!("stat value {val} exceeds limit {max_val} in {trimmed:?}"));
        }
        let idx = stat_index(stat_str)
            .ok_or_else(|| format!("unknown stat name {stat_str:?}"))?;
        out[idx] = val as u8;
    }
    Ok(())
}

fn parse_header(line: &str) -> Result<(showdown_core::dex::SpeciesId, ItemId, Gender), String> {
    let (before_item, item) = if let Some((head, item_name)) = line.rsplit_once(" @ ") {
        let item_trimmed = item_name.trim();
        if item_trimmed.is_empty() {
            (head.trim(), ItemId::NONE)
        } else {
            let id = Dex::item_by_name(item_trimmed);
            if id.is_none() {
                return Err(format!("unknown item: {item_trimmed}"));
            }
            (head.trim(), id)
        }
    } else if let Some((head, item_name)) = line.rsplit_once('@') {
        let item_trimmed = item_name.trim();
        if item_trimmed.is_empty() {
            (head.trim(), ItemId::NONE)
        } else {
            let id = Dex::item_by_name(item_trimmed);
            if !id.is_none() {
                (head.trim(), id)
            } else {
                (line.trim(), ItemId::NONE)
            }
        }
    } else {
        (line.trim(), ItemId::NONE)
    };

    let mut head = before_item;
    let mut gender = Gender::None;
    for (suffix, g) in [
        (" (M)", Gender::Male),
        (" (F)", Gender::Female),
        (" (N)", Gender::Genderless),
        (" (m)", Gender::Male),
        (" (f)", Gender::Female),
        (" (n)", Gender::Genderless),
    ] {
        if let Some(stripped) = head.strip_suffix(suffix) {
            gender = g;
            head = stripped.trim_end();
            break;
        }
    }

    if head.ends_with(')') {
        if let Some(open) = head.rfind('(') {
            let inner = head[open + 1..head.len() - 1].trim();
            let sp = Dex::species_by_name(inner);
            if !sp.is_none() {
                return Ok((sp, item, gender));
            }
        }
    }

    let sp = Dex::species_by_name(head);
    if sp.is_none() {
        return Err(format!("unknown species: {head}"));
    }
    Ok((sp, item, gender))
}

fn normalize_battle_forme(cfg: &mut SetConfig) {
    let sp = Dex::species(cfg.species);
    let reverted = if sp.is_mega || sp.is_primal {
        // Match TeamValidator::validateSet: Mega/Primal-listed sets revert to base battle entry forme
        // (so Floette-Mega -> Floette-Eternal, Blastoise-Mega -> Blastoise).
        if !sp.required_item.is_none() {
            let from = Dex::item(sp.required_item).mega_evolves_from;
            if !from.is_none() {
                from
            } else {
                sp.base_species
            }
        } else {
            sp.base_species
        }
    } else {
        let fallback_name = match sp.id {
            "palafinhero" => Some("Palafin"),
            "terapagosterastal" | "terapagosstellar" => Some("Terapagos"),
            "aegislashblade" => Some("Aegislash"),
            "mimikyubusted" => Some("Mimikyu"),
            "ogerpontealtera" => Some("Ogerpon"),
            "ogerponwellspringtera" => Some("Ogerpon-Wellspring"),
            "ogerponhearthflametera" => Some("Ogerpon-Hearthflame"),
            "ogerponcornerstonetera" => Some("Ogerpon-Cornerstone"),
            _ => None,
        };
        fallback_name
            .map(Dex::species_by_name)
            .unwrap_or(showdown_core::dex::SpeciesId::NONE)
    };
    if !reverted.is_none() {
        cfg.species = reverted;
    }
    let resolved_sp = Dex::species(cfg.species);
    let valid_ability = !cfg.ability.is_none()
        && resolved_sp
            .abilities
            .iter()
            .any(|&a| !a.is_none() && a == cfg.ability);
    if !valid_ability && !resolved_sp.abilities[0].is_none() {
        cfg.ability = resolved_sp.abilities[0];
    }
}

fn parse_block(block: &str, format: &FormatConfig) -> Result<ParsedSet, String> {
    let lines: Vec<&str> = block
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return Err("empty set block".to_owned());
    }

    let (species, item, gender) = parse_header(lines[0])?;
    let default_level = if format.adjust_level > 0 {
        format.adjust_level
    } else {
        100
    };
    let mut cfg = SetConfig {
        species,
        item,
        gender,
        level: default_level,
        happiness: 255,
        ..SetConfig::default()
    };

    let ev_max = if format.mod_id == ModId::Champions { 32 } else { 252 };
    let mut has_evs = false;

    for &line in &lines[1..] {
        if let Some(rest) = line.strip_prefix('-') {
            let mv_name = rest.trim();
            if mv_name.is_empty() || (cfg.move_count as usize) >= 4 {
                continue;
            }
            let mid = Dex::move_by_name(mv_name);
            if mid.is_none() {
                return Err(format!("unknown move: {mv_name}"));
            }
            let idx = cfg.move_count as usize;
            if cfg.moves[..idx].contains(&mid) {
                return Err(format!(
                    "duplicate move {:?} on {}",
                    mv_name,
                    Dex::species(cfg.species).name
                ));
            }
            cfg.moves[idx] = mid;
            cfg.move_count += 1;
        } else if let Some((raw_key, rest)) = line.split_once(':') {
            let key = raw_key.trim().to_ascii_lowercase();
            let val = rest.trim();
            match key.as_str() {
                "ability" => {
                    if !val.is_empty() {
                        let ab = Dex::ability_by_name(val);
                        if ab.is_none() {
                            return Err(format!("unknown ability: {val}"));
                        }
                        cfg.ability = ab;
                    }
                }
                "level" => {
                    let lvl: u8 = val
                        .parse()
                        .map_err(|_| format!("invalid level: {rest}"))?;
                    cfg.level = lvl.clamp(1, 100);
                }
                "tera type" => {
                    let t = Type::from_name(val);
                    if t == Type::None && !val.is_empty() {
                        return Err(format!("unknown tera type: {val}"));
                    }
                    cfg.tera_type = t;
                }
                "happiness" => {
                    cfg.happiness = val
                        .parse()
                        .map_err(|_| format!("invalid happiness: {rest}"))?;
                }
                "evs" => {
                    parse_stat_line(rest, &mut cfg.evs, ev_max)?;
                    has_evs = true;
                }
                "ivs" => {
                    parse_stat_line(rest, &mut cfg.ivs, 31)?;
                }
                "shiny" | "gigantamax" | "dynamax level" | "ball" | "language" => continue,
                _ => return Err(format!("unrecognized set attribute line: {line:?}")),
            }
        } else if line.len() > 7 && line.as_bytes()[line.len() - 7..].eq_ignore_ascii_case(b" nature")
        {
            let nat_name = line[..line.len() - 7].trim();
            let nat = Dex::nature_by_name(nat_name);
            if Dex::nature(nat).id.is_empty() {
                return Err(format!("unknown nature: {nat_name}"));
            }
            cfg.nature = nat;
        }
    }

    if cfg.move_count == 0 {
        return Err(format!("set for {} has no moves", Dex::species(cfg.species).name));
    }

    normalize_battle_forme(&mut cfg);

    if has_evs {
        let sum: u16 = cfg.evs.iter().map(|&v| v as u16).sum();
        let max_sum = if format.mod_id == ModId::Champions { 66 } else { 510 };
        if sum > max_sum {
            return Err(format!(
                "{} EV/Stat Point total {} exceeds format limit {}",
                Dex::species(cfg.species).name,
                sum,
                max_sum
            ));
        }
    }

    Ok(ParsedSet { set: cfg })
}

/// Validate VGC roster size, Species Clause, and Item Clause before starting a battle.
pub fn validate_battle_team(sets: &[ParsedSet], format: &FormatConfig) -> Result<(), String> {
    if format.picked_team_size > 0 && sets.len() < format.picked_team_size as usize {
        return Err(format!(
            "team has {} Pokemon, fewer than picked team size {}",
            sets.len(),
            format.picked_team_size
        ));
    }
    let mut seen_species = Vec::with_capacity(sets.len());
    let mut seen_items = Vec::with_capacity(sets.len());
    for ps in sets {
        let sp = Dex::species(ps.set.species);
        let sp_key = if sp.num > 0 {
            sp.num as i32
        } else {
            sp.base_species.0 as i32 + 100_000
        };
        if seen_species.contains(&sp_key) {
            return Err(format!("Species Clause violation: duplicate {}", sp.name));
        }
        seen_species.push(sp_key);
        if !ps.set.item.is_none() {
            if seen_items.contains(&ps.set.item) {
                return Err(format!(
                    "Item Clause violation: duplicate item {}",
                    Dex::item(ps.set.item).name
                ));
            }
            seen_items.push(ps.set.item);
        }
    }
    Ok(())
}

/// Parse a Showdown team paste (up to 6 Pokémon) into validated `SetConfig` sets.
pub fn parse_paste(paste: &str, format: &FormatConfig) -> Result<Vec<ParsedSet>, String> {
    let mut sets = Vec::with_capacity(6);
    let mut current = String::new();
    for raw_line in paste.lines() {
        if raw_line.trim().is_empty() {
            if !current.trim().is_empty() {
                sets.push(parse_block(&current, format)?);
                current.clear();
            }
        } else {
            current.push_str(raw_line);
            current.push('\n');
        }
    }
    if !current.trim().is_empty() {
        sets.push(parse_block(&current, format)?);
    }
    if sets.is_empty() || sets.len() > 6 {
        return Err(format!("team must have 1..=6 Pokemon, got {}", sets.len()));
    }
    Ok(sets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use showdown_core::state::PokemonState;

    #[test]
    fn parses_champions_mega_sets_like_team_validator() {
        let paste = "\
Floette-Mega @ Floettite
Ability: Fairy Aura
Level: 50
EVs: 4 HP / 20 Def / 10 SpA / 32 Spe
Timid Nature
- Moonblast
- Light of Ruin
- Protect
- Tailwind

Glimmora-Mega @ Glimmoranite
Ability: Adaptability
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Modest Nature
- Sludge Bomb
- Power Gem
- Earth Power
- Spiky Shield

Staraptor-Mega @ Staraptite
Ability: Contrary
Level: 50
EVs: 32 Atk / 2 Def / 32 Spe
Jolly Nature
- Brave Bird
- Close Combat
- U-turn
- Quick Attack
";
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let parsed = parse_paste(paste, &fmt).expect("parse mega team");
        assert_eq!(parsed.len(), 3);
        assert_eq!(Dex::species(parsed[0].set.species).name, "Floette-Eternal");
        assert_eq!(Dex::ability(parsed[0].set.ability).name, "Flower Veil");
        assert_eq!(Dex::species(parsed[1].set.species).name, "Glimmora");
        assert_eq!(Dex::ability(parsed[1].set.ability).name, "Toxic Debris");
        assert_eq!(Dex::species(parsed[2].set.species).name, "Staraptor");
        assert_eq!(Dex::ability(parsed[2].set.ability).name, "Intimidate");

        // Floette-Eternal Modest/Timid SP calc check: baseHP=74 + 4 + 75 = 153
        let st = PokemonState::from_set(&parsed[0].set, &fmt);
        assert_eq!(st.maxhp, 153);
    }

    #[test]
    fn parses_regf_nickname_gender_ivs_tera() {
        let paste = "\
Tony (Incineroar) (M) @ Sitrus Berry
Ability: Intimidate
Level: 50
Tera Type: Ghost
EVs: 252 HP / 4 Atk / 100 Def / 140 SpD / 12 Spe
IVs: 0 SpA
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot
";
        let fmt = FormatConfig::gen9_vgc_reg_f();
        let parsed = parse_paste(paste, &fmt).expect("parse reg f");
        assert_eq!(Dex::species(parsed[0].set.species).name, "Incineroar");
        assert_eq!(parsed[0].set.gender, Gender::Male);
        assert_eq!(parsed[0].set.tera_type, Type::Ghost);
        assert_eq!(parsed[0].set.ivs[3], 0);
        let ots = parsed[0].ots_set(&fmt);
        assert!(Dex::nature(ots.nature).id.is_empty());
    }

    #[test]
    fn rejects_invalid_pastes() {
        let fmt = FormatConfig::champions_vgc_reg_mb();
        assert!(parse_paste("", &fmt).is_err());
        let bad_species = "NotAPokemon @ Sitrus Berry\nAbility: Intimidate\n- Fake Out\n";
        assert!(parse_paste(bad_species, &fmt).is_err());
        let bad_move = "Incineroar @ Sitrus Berry\nAbility: Intimidate\n- Fake Move Name\n";
        assert!(parse_paste(bad_move, &fmt).is_err());
        let bad_sp = "Incineroar @ Sitrus Berry\nAbility: Intimidate\nEVs: 32 HP / 32 Atk / 10 Def\n- Fake Out\n";
        assert!(parse_paste(bad_sp, &fmt).is_err());
        let bad_dup_move = "Incineroar @ Sitrus Berry\nAbility: Intimidate\n- Fake Out\n- fakeout\n";
        assert!(parse_paste(bad_dup_move, &fmt).is_err());
        let bad_typo_key = "Incineroar @ Sitrus Berry\nAbility: Intimidate\nEvz: 32 HP\n- Fake Out\n";
        assert!(parse_paste(bad_typo_key, &fmt).is_err());
    }

    #[test]
    fn parses_flexible_at_and_case_insensitive_attrs_and_battle_formes() {
        let fmt = FormatConfig::gen9_vgc_reg_f();
        let paste = "\
Tony (Incineroar)@Sitrus Berry
ability: Intimidate
evs: 252 HP / 4 Atk / 252 Spe
jolly nature
- Fake Out

Palafin-Hero@Mystic Water
Ability: Zero to Hero
- Jet Punch
";
        let parsed = parse_paste(paste, &fmt).expect("parse flexible attrs");
        assert_eq!(Dex::item(parsed[0].set.item).name, "Sitrus Berry");
        assert_eq!(parsed[0].set.evs[Stat::Spe as usize], 252);
        assert_eq!(Dex::nature(parsed[0].set.nature).name, "Jolly");
        assert_eq!(Dex::species(parsed[1].set.species).name, "Palafin");
    }

    #[test]
    fn validate_battle_team_enforces_vgc_rules() {
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let too_small = parse_paste(
            "Incineroar @ Sitrus Berry\nAbility: Intimidate\n- Fake Out\n\n\
             Whimsicott @ Focus Sash\nAbility: Prankster\n- Moonblast\n",
            &fmt,
        )
        .unwrap();
        assert!(validate_battle_team(&too_small, &fmt).is_err());

        let dup_item = parse_paste(
            "Incineroar @ Sitrus Berry\nAbility: Intimidate\n- Fake Out\n\n\
             Whimsicott @ Sitrus Berry\nAbility: Prankster\n- Moonblast\n\n\
             Garchomp @ Life Orb\nAbility: Rough Skin\n- Earthquake\n\n\
             Farigiraf @ Safety Goggles\nAbility: Armor Tail\n- Psychic Noise\n",
            &fmt,
        )
        .unwrap();
        assert!(validate_battle_team(&dup_item, &fmt).is_err());

        let dup_species = parse_paste(
            "Indeedee @ Sitrus Berry\nAbility: Inner Focus\n- Expanding Force\n\n\
             Indeedee-F @ Safety Goggles\nAbility: Psychic Surge\n- Follow Me\n\n\
             Garchomp @ Life Orb\nAbility: Rough Skin\n- Earthquake\n\n\
             Whimsicott @ Focus Sash\nAbility: Prankster\n- Moonblast\n",
            &fmt,
        )
        .unwrap();
        assert!(validate_battle_team(&dup_species, &fmt).is_err());
    }
}
