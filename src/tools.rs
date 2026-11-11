//! Narzędzia gracza: pędzel, rodzaje malowania, bufor brył i nakładki na obraz świata.

use super::*;

/// Co aktualnie stawia pędzel. Materiał to zwykłe malowanie (jak od kroku 1);
/// mieszaniny to krok 7 — ten sam Material::Water pod spodem, inny skład.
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
            PaintKind::Mash => materials::composition::weighted_liquid_color(
                &materials::composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol),
            ),
            PaintKind::PureEthanol => materials::composition::weighted_liquid_color(
                &materials::composition::pure(SubstanceId::Ethanol),
            ),
            PaintKind::PressureAdd    => [220, 240, 255, 255],
            PaintKind::PressureRemove => [40,  20,  80,  255],
            PaintKind::PumpPlace      => materials::properties(Material::Pump).base_color,
        }
    }

    pub(crate) fn label(self) -> &'static [u8] {
        match self {
            PaintKind::Material(Material::Sand)           => b"SAND",
            PaintKind::Material(Material::Water)          => b"WATR",
            PaintKind::Material(Material::Wall)           => b"WALL",
            PaintKind::Material(Material::Wood)           => b"WOOD",
            PaintKind::Mash                               => b"MASH",
            PaintKind::PureEthanol                        => b"ETOH",
            PaintKind::Material(Material::Iron)           => b"IRON",
            PaintKind::Material(Material::Copper)         => b"CU",
            PaintKind::Material(Material::Aluminium)      => b"AL",
            PaintKind::Material(Material::SteelPipe)      => b"STPL",
            PaintKind::Material(Material::PlasticPipe)    => b"PLST",
            PaintKind::Material(Material::Ice)            => b"ICE",
            PaintKind::Material(Material::LiquidNitrogen) => b"LN2",
            PaintKind::PressureAdd                        => b"P.+",
            PaintKind::PressureRemove                     => b"P.-",
            PaintKind::PumpPlace                          => b"PUMP",
            PaintKind::Material(Material::Empty)          => b"ERAS",
            PaintKind::Material(Material::Gunpowder)      => b"GPWD",
            PaintKind::Material(Material::Gasoline)       => b"GAS",
            PaintKind::Material(Material::Coal)           => b"COAL",
            PaintKind::Material(_)                        => b"???",
        }
    }
}

pub(crate) const PAINT_OPTIONS: [PaintKind; 20] = [
    PaintKind::Material(Material::Sand),
    PaintKind::Material(Material::Water),
    PaintKind::Material(Material::Wall),
    PaintKind::Material(Material::Wood),
    PaintKind::Material(Material::Coal),
    PaintKind::Material(Material::Gunpowder),
    PaintKind::Material(Material::Gasoline),
    PaintKind::Mash,
    PaintKind::PureEthanol,
    PaintKind::Material(Material::Iron),
    PaintKind::Material(Material::Copper),
    PaintKind::Material(Material::Aluminium),
    PaintKind::Material(Material::SteelPipe),
    PaintKind::Material(Material::PlasticPipe),
    PaintKind::Material(Material::Ice),
    PaintKind::Material(Material::LiquidNitrogen),
    PaintKind::PressureAdd,
    PaintKind::PressureRemove,
    PaintKind::PumpPlace,
    PaintKind::Material(Material::Empty),
];

pub(crate) struct Brush {
    pub(crate) paint: PaintKind,
    pub(crate) radius: isize,
    /// Kierunek pompy: 0=prawo 1=lewo 2=dół 3=góra. Cyklowane klawiszem R.
    pub(crate) pump_dir: u8,
}

/// Rysuje komórki wszystkich `RotatingBody` na już wyrenderowanym terenie.
/// Bez tego overlaya obracające się bryły byłyby całkowicie niewidoczne —
/// `RotatingBody` z założenia (Faza 2 TODO) nigdy nie trafia do
/// `grid.material`, którego jedyne dotąd używał `render_rgba_viewport`.
pub(crate) fn overlay_rotating_bodies(rgba_buf: &mut [u8], grid: &Grid, cam_x: isize, cam_y: isize) {
    for (wx, wy, material, temperature) in grid.rotating_body_render_cells() {
        let vx = wx as isize - cam_x;
        let vy = wy as isize - cam_y;
        if vx < 0 || vy < 0 || vx as usize >= VIEWPORT_W || vy as usize >= VIEWPORT_H {
            continue;
        }
        let i = (vy as usize * VIEWPORT_W + vx as usize) * 4;
        let color = materials::color_for(material, temperature);
        rgba_buf[i..i + 4].copy_from_slice(&color);
    }
}

/// Nakłada na już wyrenderowany bufor RGBA widoczny podgląd komórek
/// zebranych w buforze rysowania trybu "gravity" (Faza 1 TODO) — bez tego
/// malowanie z włączonym checkboxem byłoby całkowicie niewidoczne aż do
/// zatwierdzenia, co jest fatalne dla używalności. Blend, nie twarde
/// nadpisanie, żeby wciąż było widać oryginalny kolor materiału pod spodem
/// (łatwiej ocenić, co się właściwie narysowało).
pub(crate) fn overlay_gravity_buffer_preview(
    rgba_buf: &mut [u8],
    buffer: &std::collections::HashMap<(i32, i32), (Material, f32, f32)>,
    cam_x: isize,
    cam_y: isize,
) {
    const HIGHLIGHT: [u16; 3] = [255, 210, 60]; // bursztynowy -- wyraźnie odróżnialny od palety materiałów
    for &(wx, wy) in buffer.keys() {
        let vx = wx as isize - cam_x;
        let vy = wy as isize - cam_y;
        if vx < 0 || vy < 0 || vx as usize >= VIEWPORT_W || vy as usize >= VIEWPORT_H {
            continue; // poza aktualnie widocznym kawałkiem świata
        }
        let i = (vy as usize * VIEWPORT_W + vx as usize) * 4;
        for c in 0..3 {
            let orig = rgba_buf[i + c] as u16;
            rgba_buf[i + c] = ((orig + HIGHLIGHT[c] * 2) / 3) as u8;
        }
    }
}

/// Zamienia zebrany bufor rysowania na `FallingBody` (TODO: "przycisk-strzałka
/// pod checkboxem = commit: zamienia bufor w FallingBody i wypuszcza z
/// vel=(0,0)" — `spawn_falling_body` już zeruje prędkość przy tworzeniu).
/// Kotwica = lewy-górny róg bounding boxa narysowanego kształtu; wszystkie
/// przesunięcia w `FallingBodyCellSpec` są względem NIEJ, nie środka masy
/// (FallingBody, w przeciwieństwie do RotatingBody, nie ma pojęcia środka
/// masy — tylko sztywna translacja).
pub(crate) fn commit_gravity_buffer(
    grid: &mut Grid,
    buffer: &mut std::collections::HashMap<(i32, i32), (Material, f32, f32)>,
    spin: bool,
) {
    if buffer.is_empty() {
        println!("gravity paint: bufor pusty, nic do zatwierdzenia");
        return;
    }
    let min_x = buffer.keys().map(|(x, _)| *x).min().unwrap();
    let min_y = buffer.keys().map(|(_, y)| *y).min().unwrap();
    let n = buffer.len();
    if spin {
        let cells: Vec<simulation::rotating_body::RotatingBodyCellSpec> = buffer
            .iter()
            .map(|(&(x, y), &(material, temperature, fuel_fraction))| {
                simulation::rotating_body::RotatingBodyCellSpec {
                    dx: x - min_x, dy: y - min_y, material, temperature, fuel_fraction,
                }
            })
            .collect();
        match grid.spawn_rotating_body(min_x as f32, min_y as f32, cells) {
            Some(_idx) => println!("gravity paint (SPIN): wypuszczono obracającą się bryłę ({n} komórek)"),
            None => println!(
                "gravity paint (SPIN): odrzucono ({n} komórek — limit MAX_ROTATING_BODY_CELLS/MAX_ROTATING_BODIES, albo materiał o zerowej gęstości)"
            ),
        }
    } else {
        let cells: Vec<FallingBodyCellSpec> = buffer
            .iter()
            .map(|(&(x, y), &(material, temperature, fuel_fraction))| FallingBodyCellSpec {
                dx: x - min_x, dy: y - min_y, material, temperature, fuel_fraction,
            })
            .collect();
        match grid.spawn_falling_body(min_x as f32, min_y as f32, cells) {
            true => println!("gravity paint: wypuszczono bryłę ({n} komórek)"),
            false => println!(
                "gravity paint: odrzucono ({n} komórek — limit MAX_FALLING_BODY_CELLS albo za dużo jednoczesnych brył)"
            ),
        }
    }
    buffer.clear();
}
