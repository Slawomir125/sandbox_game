//! Brush, material palette and overlays drawn onto the world buffer.

use crate::app::{VIEWPORT_H, VIEWPORT_W};
use crate::materials::{self, Material, SubstanceId};
use crate::simulation;
use crate::simulation::falling_body::FallingBodyCellSpec;
use crate::world::grid::Grid;

/// What the brush places.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum PaintKind {
    Material(Material),
    Mash,
    PureEthanol,
    PressureAdd,
    PressureRemove,
    PumpPlace,
}

impl PaintKind {
    pub(crate) fn swatch_color(self) -> [u8; 4] {
        match self {
            PaintKind::Material(m) => materials::properties(m).base_color,
            PaintKind::Mash => materials::composition::weighted_liquid_color(&materials::composition::binary_mix(
                SubstanceId::Water,
                0.7,
                SubstanceId::Ethanol,
            )),
            PaintKind::PureEthanol => {
                materials::composition::weighted_liquid_color(&materials::composition::pure(SubstanceId::Ethanol))
            }
            PaintKind::PressureAdd => [220, 240, 255, 255],
            PaintKind::PressureRemove => [40, 20, 80, 255],
            PaintKind::PumpPlace => materials::properties(Material::Pump).base_color,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            PaintKind::Material(m) => match m {
                Material::Sand => "Sand",
                Material::Water => "Water",
                Material::Wall => "Wall",
                Material::Wood => "Wood",
                Material::Iron => "Iron",
                Material::Copper => "Copper",
                Material::Aluminium => "Aluminium",
                Material::SteelPipe => "Steel pipe",
                Material::PlasticPipe => "Plastic",
                Material::Ice => "Ice",
                Material::LiquidNitrogen => "LN2",
                Material::Empty => "Erase",
                Material::Gunpowder => "Gunpowder",
                Material::Gasoline => "Petrol",
                Material::Diesel => "Diesel",
                Material::Coal => "Coal",
                Material::Valve => "Valve",
                Material::CheckValve => "Check valve",
                Material::SparkPlug => "Spark plug",
                Material::Injector => "Injector",
                Material::Rubble => "Rubble",
                _ => "?",
            },
            PaintKind::Mash => "Mash",
            PaintKind::PureEthanol => "Ethanol",
            PaintKind::PressureAdd => "Pressure +",
            PaintKind::PressureRemove => "Pressure -",
            PaintKind::PumpPlace => "Fan",
        }
    }
}

pub(crate) const PAINT_OPTIONS: [PaintKind; 27] = [
    PaintKind::Material(Material::Sand),
    PaintKind::Material(Material::Water),
    PaintKind::Material(Material::Wall),
    PaintKind::Material(Material::Wood),
    PaintKind::Material(Material::Iron),
    PaintKind::Material(Material::Copper),
    PaintKind::Material(Material::Aluminium),
    PaintKind::Material(Material::SteelPipe),
    PaintKind::Material(Material::PlasticPipe),
    PaintKind::Material(Material::Rubble),
    PaintKind::Material(Material::Coal),
    PaintKind::Material(Material::Gunpowder),
    PaintKind::Material(Material::Gasoline),
    PaintKind::Material(Material::Diesel),
    PaintKind::Mash,
    PaintKind::PureEthanol,
    PaintKind::Material(Material::Ice),
    PaintKind::Material(Material::LiquidNitrogen),
    PaintKind::Material(Material::Valve),
    PaintKind::Material(Material::CheckValve),
    PaintKind::Material(Material::SparkPlug),
    PaintKind::Material(Material::Injector),
    PaintKind::PumpPlace,
    PaintKind::PressureAdd,
    PaintKind::PressureRemove,
    PaintKind::Material(Material::Empty),
    PaintKind::Material(Material::Gunpowder),
];

/// Number of options actually shown in the palette (the last array entry is
/// filler to an even count). Counted from the array so that a new option does
/// not push the last ones (the erasers) out of the palette.
pub(crate) const PAINT_OPTION_COUNT: usize = PAINT_OPTIONS.len() - 1;

pub(crate) struct Brush {
    pub(crate) paint: PaintKind,
    pub(crate) radius: isize,
    /// Fan direction: 0=right 1=left 2=down 3=up.
    pub(crate) pump_dir: u8,
}

/// Body cells on the rendered terrain (bodies do not go into
/// `grid.material`).
pub(crate) fn overlay_rotating_bodies(rgba_buf: &mut [u8], grid: &Grid, cam_x: isize, cam_y: isize, highlight: Option<usize>) {
    grid.render_bodies_viewport(rgba_buf, (cam_x, cam_y), VIEWPORT_W, VIEWPORT_H, |bi, mut color| {
        if highlight == Some(bi) {
            for c in color.iter_mut().take(3) {
                *c = ((*c as u16 + 255) / 2) as u8;
            }
        }
        color
    });
}

/// Preview of the shape of the body being drawn (amber highlight).
pub(crate) fn overlay_body_buffer_preview(
    rgba_buf: &mut [u8],
    buffer: &std::collections::HashMap<(i32, i32), (Material, f32, f32)>,
    cam_x: isize,
    cam_y: isize,
) {
    const HIGHLIGHT: [u16; 3] = [255, 210, 60];
    for &(wx, wy) in buffer.keys() {
        let vx = wx as isize - cam_x;
        let vy = wy as isize - cam_y;
        if vx < 0 || vy < 0 || vx as usize >= VIEWPORT_W || vy as usize >= VIEWPORT_H {
            continue;
        }
        let i = (vy as usize * VIEWPORT_W + vx as usize) * 4;
        for c in 0..3 {
            let orig = rgba_buf[i + c] as u16;
            rgba_buf[i + c] = ((orig + HIGHLIGHT[c] * 2) / 3) as u8;
        }
    }
}

/// Turns the drawn shape into a body: a rotating one (`spin`) or one that only
/// falls. Returns a message for the status bar.
pub(crate) fn commit_body_buffer(
    grid: &mut Grid,
    buffer: &mut std::collections::HashMap<(i32, i32), (Material, f32, f32)>,
    spin: bool,
    fixed: bool,
) -> String {
    if buffer.is_empty() {
        return "Nothing drawn".into();
    }
    let min_x = buffer.keys().map(|(x, _)| *x).min().unwrap();
    let min_y = buffer.keys().map(|(_, y)| *y).min().unwrap();
    let n = buffer.len();
    let msg = if spin {
        let cells: Vec<simulation::rotating_body::RotatingBodyCellSpec> = buffer
            .iter()
            .map(|(&(x, y), &(material, temperature, fuel_fraction))| simulation::rotating_body::RotatingBodyCellSpec {
                dx: x - min_x,
                dy: y - min_y,
                material,
                temperature,
                fuel_fraction,
            })
            .collect();
        match grid.spawn_rotating_body(min_x as f32, min_y as f32, cells) {
            Some(idx) => {
                if fixed {
                    grid.set_body_fixed(idx, true);
                }
                format!("Body {idx} created ({n} cells, {:.1} kg)", grid.body_mass_kg(idx))
            }
            None => format!("Rejected ({n} cells: limit or zero density)"),
        }
    } else {
        let cells: Vec<FallingBodyCellSpec> = buffer
            .iter()
            .map(|(&(x, y), &(material, temperature, fuel_fraction))| FallingBodyCellSpec {
                dx: x - min_x,
                dy: y - min_y,
                material,
                temperature,
                fuel_fraction,
            })
            .collect();
        if grid.spawn_falling_body(min_x as f32, min_y as f32, cells) {
            format!("Falling body ({n} cells)")
        } else {
            format!("Rejected ({n} cells)")
        }
    };
    buffer.clear();
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every option in the array (except the filler) is visible in the palette:
    /// a new entry must not push the eraser out of the palette.
    #[test]
    fn palette_shows_every_option_including_eraser() {
        let shown = &PAINT_OPTIONS[..PAINT_OPTION_COUNT];
        assert!(shown.contains(&PaintKind::Material(Material::Empty)), "eraser missing from the palette");
        assert!(shown.contains(&PaintKind::Material(Material::CheckValve)));
        for (k, opt) in shown.iter().enumerate() {
            assert!(!shown[..k].contains(opt), "duplicate palette entry {}", opt.label());
        }
        assert_eq!(shown.len() % 2, 0, "palette laid out in two columns");
    }
}
