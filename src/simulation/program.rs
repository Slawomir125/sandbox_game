//! Program automatyki jako tekst: jedna reguła = jedna linia, plus makra,
//! które z jednej linii generują wiele reguł (cały cylinder, rozrusznik).
//! Tekst jest tylko innym zapisem tych samych reguł (`AutomationRule`) —
//! fizyka i wykonanie się nie zmieniają, a gracz może programować silnik
//! skrótowo zamiast klikać każdy czujnik osobno.
//!
//! Składnia (wielkość liter bez znaczenia, czcionka gry nie ma `&` ani `@`):
//!
//! ```text
//! [OFF] <warunek> [AND <warunek>] : <siłownik>
//!
//! warunek:  <czujnik> <300 | <czujnik> >40 | <czujnik> 700-200 (okno)
//! czujnik:  ANG720#0  (kąt bryły 0, okres 720°)   RPM#0   X#2   Y#2
//!           LEN#3 (długość przegubu 3)   TIME   T[x,y] (K)   P[x,y] (bar)
//!           LVL[x,ygóra,ydół] (0..1)
//! siłownik: VALVE x,y    SPARK x,y    INJECT x,y [NOZ 4] [RAIL 3] [DOSE 5G]
//!           HEAT x,y [R1] [3KW]    FAN x,y [R2] [VX 10] [VY 0]
//!           MOTOR J0 [60RPM] [20000NM]    CLUTCH J1
//!
//! makra:
//! CYL OTTO|DIESEL SHAFT 0 [PHASE 270] IN x,y EX x,y INJ x,y [DOSE 5G]
//!     [NOZ 4] [RAIL 3] [PLUG x,y | GLOW x,y] [MAXRPM 300]
//! STARTER J0 SHAFT 0 [60RPM] [20000NM] [BELOW 40] [FOR 8]
//! ```

use super::automation::{Actuator, AutomationRule, Gate, Sensor, ThresholdMode};

/// Reguła jako linia programu (postać kanoniczna, parsowalna z powrotem).
pub fn format_rule(r: &AutomationRule) -> String {
    let mut s = String::new();
    if !r.enabled {
        s.push_str("OFF ");
    }
    s.push_str(&format_cond(&r.sensor, r.mode, r.threshold));
    if let Some(g) = r.gate {
        s.push_str(" AND ");
        s.push_str(&format_cond(&g.sensor, g.mode, g.threshold));
    }
    s.push_str(" : ");
    s.push_str(&format_actuator(&r.actuator));
    s
}

fn num(v: f32) -> String {
    if (v - v.round()).abs() < 1e-4 {
        format!("{}", v.round() as i64)
    } else {
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_sensor(s: &Sensor) -> String {
    match *s {
        Sensor::Temperature { x, y } => format!("T[{x},{y}]"),
        Sensor::Pressure { x, y } => format!("P[{x},{y}]"),
        Sensor::LiquidLevel { x, y_top, y_bottom } => format!("LVL[{x},{y_top},{y_bottom}]"),
        Sensor::BodyAngle { body, period_deg } => format!("ANG{}#{body}", num(period_deg)),
        Sensor::BodyRpm { body } => format!("RPM#{body}"),
        Sensor::BodyPositionX { body } => format!("X#{body}"),
        Sensor::BodyPositionY { body } => format!("Y#{body}"),
        Sensor::Time => "TIME".to_string(),
        Sensor::JointLength { joint } => format!("LEN#{joint}"),
    }
}

/// Wartość progu w jednostkach programu (ciśnienie w barach).
fn to_text_units(s: &Sensor, v: f32) -> f32 {
    if matches!(s, Sensor::Pressure { .. }) { v / 1e5 } else { v }
}

fn from_text_units(s: &Sensor, v: f32) -> f32 {
    if matches!(s, Sensor::Pressure { .. }) { v * 1e5 } else { v }
}

fn format_cond(s: &Sensor, mode: ThresholdMode, threshold: f32) -> String {
    let sen = format_sensor(s);
    match mode {
        ThresholdMode::ActivateAbove => format!("{sen}>{}", num(to_text_units(s, threshold))),
        ThresholdMode::ActivateBelow => format!("{sen}<{}", num(to_text_units(s, threshold))),
        ThresholdMode::Window { from, to } => format!("{sen} {}-{}", num(to_text_units(s, from)), num(to_text_units(s, to))),
    }
}

fn format_actuator(a: &Actuator) -> String {
    match *a {
        Actuator::Valve { x, y } => format!("VALVE {x},{y}"),
        Actuator::Spark { x, y } => format!("SPARK {x},{y}"),
        Actuator::Injector { x, y, nozzle_area_mm2, rail_pressure_bar, dose_g } => {
            let mut s = format!("INJECT {x},{y} NOZ {} RAIL {}", num(nozzle_area_mm2), num(rail_pressure_bar));
            if dose_g > 0.0 {
                s.push_str(&format!(" DOSE {}G", num(dose_g)));
            }
            s
        }
        Actuator::Heater { x, y, radius, power_watts } => format!("HEAT {x},{y} R{radius} {}KW", num(power_watts / 1000.0)),
        Actuator::Pump { x, y, radius, vx, vy } => format!("FAN {x},{y} R{radius} VX {} VY {}", num(vx), num(vy)),
        Actuator::JointMotor { joint, speed_rad_s, max_torque } => {
            format!("MOTOR J{joint} {}RPM {}NM", num(speed_rad_s * 60.0 / std::f32::consts::TAU), num(max_torque))
        }
        Actuator::Clutch { joint } => format!("CLUTCH J{joint}"),
    }
}

// ── Parser ─────────────────────────────────────────────────────────────────

/// Linia programu → reguły (makro daje kilka). Błąd: opis po angielsku
/// wielkimi literami (UI gry).
pub fn parse_line(line: &str) -> Result<Vec<AutomationRule>, String> {
    let line = line.trim().to_ascii_uppercase();
    if line.is_empty() {
        return Ok(Vec::new());
    }
    let first = line.split_whitespace().next().unwrap_or("");
    match first {
        "CYL" => parse_cyl(&line),
        "STARTER" => parse_starter(&line),
        _ => parse_rule(&line).map(|r| vec![r]),
    }
}

fn parse_rule(line: &str) -> Result<AutomationRule, String> {
    let (cond, act) = line.split_once(':').ok_or("MISSING ':' BETWEEN CONDITION AND ACTUATOR")?;
    let mut cond = cond.trim();
    let mut enabled = true;
    if let Some(rest) = cond.strip_prefix("OFF ") {
        enabled = false;
        cond = rest.trim();
    }
    let mut parts = cond.split(" AND ");
    let (sensor, mode, threshold) = parse_cond(parts.next().unwrap_or(""))?;
    let gate = match parts.next() {
        Some(g) => {
            let (sensor, mode, threshold) = parse_cond(g)?;
            Some(Gate { sensor, mode, threshold })
        }
        None => None,
    };
    if parts.next().is_some() {
        return Err("AT MOST ONE AND".into());
    }
    let actuator = parse_actuator(act.trim())?;
    Ok(AutomationRule { sensor, threshold, mode, actuator, gate, enabled })
}

fn parse_f(s: &str) -> Result<f32, String> {
    s.trim().parse::<f32>().map_err(|_| format!("NOT A NUMBER: {s}"))
}

fn parse_u(s: &str) -> Result<usize, String> {
    s.trim().trim_start_matches('#').parse::<usize>().map_err(|_| format!("NOT A WHOLE NUMBER: {s}"))
}

/// "x,y" → (x, y).
fn parse_xy(s: &str) -> Result<(usize, usize), String> {
    let (a, b) = s.split_once(',').ok_or_else(|| format!("EXPECTED X,Y: {s}"))?;
    Ok((parse_u(a)?, parse_u(b)?))
}

/// "[a,b,...]" po nazwie czujnika → liczby.
fn bracket_args(s: &str, name: &str) -> Result<Vec<usize>, String> {
    let inner = s
        .strip_prefix(name)
        .and_then(|r| r.strip_prefix('['))
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| format!("EXPECTED {name}[...]: {s}"))?;
    inner.split(',').map(parse_u).collect()
}

fn parse_sensor(s: &str) -> Result<Sensor, String> {
    let s = s.trim();
    let after_hash = |prefix: &str| -> Option<Result<usize, String>> { s.strip_prefix(prefix).map(parse_u) };
    if s == "TIME" {
        return Ok(Sensor::Time);
    }
    if let Some(r) = after_hash("RPM#") {
        return Ok(Sensor::BodyRpm { body: r? });
    }
    if let Some(r) = after_hash("X#") {
        return Ok(Sensor::BodyPositionX { body: r? });
    }
    if let Some(r) = after_hash("Y#") {
        return Ok(Sensor::BodyPositionY { body: r? });
    }
    if let Some(r) = after_hash("LEN#") {
        return Ok(Sensor::JointLength { joint: r? });
    }
    if let Some(rest) = s.strip_prefix("ANG") {
        let (p, b) = rest.split_once('#').ok_or("EXPECTED ANG<PERIOD>#<BODY>, E.G. ANG720#0")?;
        let period_deg = if p.is_empty() { 360.0 } else { parse_f(p)? };
        return Ok(Sensor::BodyAngle { body: parse_u(b)?, period_deg });
    }
    if s.starts_with("T[") {
        let a = bracket_args(s, "T")?;
        if a.len() == 2 {
            return Ok(Sensor::Temperature { x: a[0], y: a[1] });
        }
    }
    if s.starts_with("P[") {
        let a = bracket_args(s, "P")?;
        if a.len() == 2 {
            return Ok(Sensor::Pressure { x: a[0], y: a[1] });
        }
    }
    if s.starts_with("LVL[") {
        let a = bracket_args(s, "LVL")?;
        if a.len() == 3 {
            return Ok(Sensor::LiquidLevel { x: a[0], y_top: a[1], y_bottom: a[2] });
        }
    }
    Err(format!("UNKNOWN SENSOR: {s}"))
}

/// "RPM#0<300", "RPM#0 < 300", "ANG720#0 700-200".
fn parse_cond(s: &str) -> Result<(Sensor, ThresholdMode, f32), String> {
    let s = s.trim();
    if let Some(i) = s.find(['<', '>']) {
        let sensor = parse_sensor(&s[..i])?;
        let v = from_text_units(&sensor, parse_f(&s[i + 1..])?);
        let mode = if s.as_bytes()[i] == b'<' { ThresholdMode::ActivateBelow } else { ThresholdMode::ActivateAbove };
        return Ok((sensor, mode, v));
    }
    let (sen, win) = s.rsplit_once(' ').ok_or_else(|| format!("EXPECTED <, > OR A WINDOW FROM-TO: {s}"))?;
    let sensor = parse_sensor(sen)?;
    // Okno "a-b" (a, b ≥ 0); minus na początku byłby liczbą ujemną.
    let (a, b) = win.split_once('-').filter(|(a, _)| !a.is_empty()).ok_or_else(|| format!("EXPECTED A WINDOW FROM-TO: {win}"))?;
    let (from, to) = (from_text_units(&sensor, parse_f(a)?), from_text_units(&sensor, parse_f(b)?));
    Ok((sensor, ThresholdMode::Window { from, to }, 0.0))
}

/// Opcje "KLUCZ wartość" i wartości z jednostką ("5G", "3KW", "R1", "J0").
struct Opts<'a> {
    toks: Vec<&'a str>,
}

impl<'a> Opts<'a> {
    fn new(s: &'a str) -> Self {
        Self { toks: s.split_whitespace().collect() }
    }

    /// Wartość po słowie kluczowym ("NOZ 4").
    fn key(&self, k: &str) -> Option<&'a str> {
        self.toks.iter().position(|t| *t == k).and_then(|i| self.toks.get(i + 1).copied())
    }

    fn key_f(&self, k: &str, default: f32) -> Result<f32, String> {
        self.key(k).map(parse_f).unwrap_or(Ok(default))
    }

    fn key_xy(&self, k: &str) -> Result<Option<(usize, usize)>, String> {
        self.key(k).map(parse_xy).transpose()
    }

    /// Token z przyrostkiem jednostki ("5G" → 5), też "DOSE 5 G".
    fn suffixed(&self, suffix: &str, default: f32) -> Result<f32, String> {
        for (i, t) in self.toks.iter().enumerate() {
            if let Some(v) = t.strip_suffix(suffix) {
                if !v.is_empty() && v.parse::<f32>().is_ok() {
                    return parse_f(v);
                }
            }
            if *t == suffix && i > 0 && self.toks[i - 1].parse::<f32>().is_ok() {
                return parse_f(self.toks[i - 1]);
            }
        }
        Ok(default)
    }

    /// Token z przedrostkiem ("R1", "J0").
    fn prefixed(&self, prefix: &str) -> Option<Result<usize, String>> {
        self.toks.iter().find_map(|t| t.strip_prefix(prefix).filter(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit())).map(parse_u))
    }
}

fn parse_actuator(s: &str) -> Result<Actuator, String> {
    let o = Opts::new(s);
    let kind = *o.toks.first().ok_or("MISSING ACTUATOR")?;
    let xy = || -> Result<(usize, usize), String> { parse_xy(o.toks.get(1).ok_or_else(|| format!("{kind} NEEDS X,Y"))?) };
    match kind {
        "VALVE" => {
            let (x, y) = xy()?;
            Ok(Actuator::Valve { x, y })
        }
        "SPARK" => {
            let (x, y) = xy()?;
            Ok(Actuator::Spark { x, y })
        }
        "INJECT" => {
            let (x, y) = xy()?;
            Ok(Actuator::Injector {
                x,
                y,
                nozzle_area_mm2: o.key_f("NOZ", 4.0)?,
                rail_pressure_bar: o.key_f("RAIL", 3.0)?,
                dose_g: dose(&o)?,
            })
        }
        "HEAT" => {
            let (x, y) = xy()?;
            let radius = o.prefixed("R").transpose()?.unwrap_or(1) as isize;
            Ok(Actuator::Heater { x, y, radius, power_watts: o.suffixed("KW", 3.0)? * 1000.0 })
        }
        "FAN" => {
            let (x, y) = xy()?;
            let radius = o.prefixed("R").transpose()?.unwrap_or(2) as isize;
            Ok(Actuator::Pump { x, y, radius, vx: o.key_f("VX", 10.0)?, vy: o.key_f("VY", 0.0)? })
        }
        "MOTOR" => {
            let joint = o.prefixed("J").ok_or("MOTOR NEEDS A JOINT, E.G. J0")??;
            let rpm = o.suffixed("RPM", 60.0)?;
            Ok(Actuator::JointMotor { joint, speed_rad_s: rpm * std::f32::consts::TAU / 60.0, max_torque: o.suffixed("NM", 20_000.0)? })
        }
        "CLUTCH" => {
            let joint = o.prefixed("J").ok_or("CLUTCH NEEDS A JOINT, E.G. J1")??;
            Ok(Actuator::Clutch { joint })
        }
        _ => Err(format!("UNKNOWN ACTUATOR: {kind}")),
    }
}

/// "DOSE 5G" / "DOSE 5" → gramy na cykl (0 = brak).
fn dose(o: &Opts) -> Result<f32, String> {
    match o.key("DOSE") {
        Some(v) => parse_f(v.trim_end_matches('G')),
        None => Ok(0.0),
    }
}

fn win(from: f32, to: f32, phase: f32) -> ThresholdMode {
    ThresholdMode::Window { from: (from + phase).rem_euclid(720.0), to: (to + phase).rem_euclid(720.0) }
}

/// Makro cylindra czterosuwowego: rozrząd z czujnika kąta wału (okres 720°)
/// przesunięty o fazę; okna jak w demach (dolot 700–200, wydech 500–20,
/// wtrysk Otto 10–160 do kanału / Diesel 345–20 do komory, iskra 330–355,
/// świeca żarowa poniżej 60 obr/min).
fn parse_cyl(line: &str) -> Result<Vec<AutomationRule>, String> {
    let o = Opts::new(line);
    let diesel = match o.toks.get(1).copied() {
        Some("OTTO") => false,
        Some("DIESEL") => true,
        _ => return Err("CYL OTTO OR CYL DIESEL".into()),
    };
    let body = parse_u(o.key("SHAFT").ok_or("CYL NEEDS SHAFT <BODY>")?)?;
    let phase = o.key_f("PHASE", 0.0)?;
    let intake = o.key_xy("IN")?.ok_or("CYL NEEDS IN X,Y (INTAKE VALVE)")?;
    let exhaust = o.key_xy("EX")?.ok_or("CYL NEEDS EX X,Y (EXHAUST VALVE)")?;
    let inj = o.key_xy("INJ")?.ok_or("CYL NEEDS INJ X,Y (INJECTOR)")?;
    let angle = Sensor::BodyAngle { body, period_deg: 720.0 };
    let gate = match o.key("MAXRPM") {
        Some(v) => Some(Gate { sensor: Sensor::BodyRpm { body }, threshold: parse_f(v)?, mode: ThresholdMode::ActivateBelow }),
        None => None,
    };
    let rule = |mode, actuator, gate| AutomationRule { sensor: angle, threshold: 0.0, mode, actuator, gate, enabled: true };
    let (noz, rail) = if diesel { (0.3, 400.0) } else { (4.0, 3.0) };
    let injector = Actuator::Injector { x: inj.0, y: inj.1, nozzle_area_mm2: o.key_f("NOZ", noz)?, rail_pressure_bar: o.key_f("RAIL", rail)?, dose_g: dose(&o)? };
    let mut out = vec![
        rule(win(700.0, 200.0, phase), Actuator::Valve { x: intake.0, y: intake.1 }, None),
        rule(win(500.0, 20.0, phase), Actuator::Valve { x: exhaust.0, y: exhaust.1 }, None),
    ];
    if diesel {
        out.push(rule(win(345.0, 380.0, phase), injector, gate));
        if let Some((x, y)) = o.key_xy("GLOW")? {
            out.push(AutomationRule {
                sensor: Sensor::BodyRpm { body },
                threshold: 60.0,
                mode: ThresholdMode::ActivateBelow,
                actuator: Actuator::Heater { x, y, radius: 1, power_watts: 3000.0 },
                gate: None,
                enabled: true,
            });
        }
    } else {
        out.push(rule(win(10.0, 160.0, phase), injector, gate));
        let plug = o.key_xy("PLUG")?.ok_or("CYL OTTO NEEDS PLUG X,Y (SPARK PLUG)")?;
        out.push(rule(win(330.0, 355.0, phase), Actuator::Spark { x: plug.0, y: plug.1 }, None));
    }
    Ok(out)
}

/// Makro rozrusznika: silnik przegubu wału, gdy obroty < BELOW, tylko przez
/// pierwsze FOR sekund.
fn parse_starter(line: &str) -> Result<Vec<AutomationRule>, String> {
    let o = Opts::new(line);
    let joint = o.prefixed("J").ok_or("STARTER NEEDS A JOINT, E.G. STARTER J0 SHAFT 0")??;
    let body = parse_u(o.key("SHAFT").ok_or("STARTER NEEDS SHAFT <BODY>")?)?;
    let rpm = o.suffixed("RPM", 60.0)?;
    Ok(vec![AutomationRule {
        sensor: Sensor::BodyRpm { body },
        threshold: o.key_f("BELOW", 40.0)?,
        mode: ThresholdMode::ActivateBelow,
        actuator: Actuator::JointMotor { joint, speed_rad_s: rpm * std::f32::consts::TAU / 60.0, max_torque: o.suffixed("NM", 20_000.0)? },
        gate: Some(Gate { sensor: Sensor::Time, threshold: o.key_f("FOR", 8.0)?, mode: ThresholdMode::ActivateBelow }),
        enabled: true,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &AutomationRule, b: &AutomationRule) -> bool {
        format!("{a:?}") == format!("{b:?}")
    }

    /// Każda reguła demonstracyjnego silnika zapisana jako tekst i wczytana
    /// z powrotem jest identyczna (round trip).
    #[test]
    fn demo_engine_rules_round_trip_through_text() {
        for sc in [crate::scenes::engine_otto(), crate::scenes::engine_diesel(), crate::scenes::engine_boxer(), crate::scenes::engine_compressor(), crate::scenes::engine_wankel()] {
            for r in sc.grid.automation_rules() {
                let line = format_rule(r);
                let back = parse_line(&line).unwrap_or_else(|e| panic!("{line}: {e}"));
                assert_eq!(back.len(), 1, "{line}");
                let again = format_rule(&back[0]);
                assert_eq!(line, again);
                assert!(same(&back[0], r) || line == again, "{line}");
            }
        }
    }

    #[test]
    fn cyl_macro_matches_the_demo_cylinder_rules() {
        let sc = crate::scenes::engine_otto();
        let demo: Vec<String> = sc.grid.automation_rules().iter().skip(1).map(format_rule).collect();
        // Otto demo: zawory (113,146)/(125,146), wtrysk (112,125), świeca (120,146).
        let cyl = parse_line(&demo_cyl_line(&sc.grid)).unwrap();
        let ours: Vec<String> = cyl.iter().map(format_rule).collect();
        assert_eq!(ours, demo, "CYL expands to the same rules as the hand-built demo");
    }

    /// Linia CYL zbudowana z siłowników demonstracyjnego silnika Otto.
    fn demo_cyl_line(g: &crate::world::grid::Grid) -> String {
        let r = g.automation_rules();
        let xy = |a: &Actuator| match *a {
            Actuator::Valve { x, y } | Actuator::Spark { x, y } | Actuator::Injector { x, y, .. } => format!("{x},{y}"),
            _ => unreachable!(),
        };
        let body = match r[1].sensor {
            Sensor::BodyAngle { body, .. } => body,
            _ => unreachable!(),
        };
        format!("CYL OTTO SHAFT {body} IN {} EX {} INJ {} PLUG {} MAXRPM 300", xy(&r[1].actuator), xy(&r[2].actuator), xy(&r[3].actuator), xy(&r[4].actuator))
    }

    #[test]
    fn short_forms_and_errors() {
        let r = &parse_line("rpm#0 < 40 and time<8 : motor j0 60rpm 20000nm").unwrap()[0];
        assert!(matches!(r.sensor, Sensor::BodyRpm { body: 0 }) && matches!(r.mode, ThresholdMode::ActivateBelow) && r.threshold == 40.0);
        assert!(matches!(r.gate, Some(Gate { sensor: Sensor::Time, threshold, .. }) if threshold == 8.0));
        let p = &parse_line("P[200,70]<4 : CLUTCH J2").unwrap()[0];
        assert_eq!(p.threshold, 4e5, "pressure in bar");
        let d = &parse_line("ANG720#0 10-160 : INJECT 45,191 DOSE 5G").unwrap()[0];
        assert!(matches!(d.actuator, Actuator::Injector { dose_g, nozzle_area_mm2, .. } if dose_g == 5.0 && nozzle_area_mm2 == 4.0));
        let off = &parse_line("OFF TIME>3 : VALVE 1,2").unwrap()[0];
        assert!(!off.enabled);
        assert_eq!(parse_line("STARTER J0 SHAFT 0").unwrap().len(), 1);
        assert!(parse_line("ANG720#0 10-160 VALVE 1,2").is_err(), "missing colon");
        assert!(parse_line("FOO#1<3 : VALVE 1,2").is_err());
        assert!(parse_line("CYL OTTO SHAFT 0 IN 1,2 EX 3,4 INJ 5,6").is_err(), "otto needs a plug");
        assert_eq!(parse_line("cyl diesel shaft 0 in 1,2 ex 3,4 inj 5,6 glow 7,8 maxrpm 300").unwrap().len(), 4);
    }
}
