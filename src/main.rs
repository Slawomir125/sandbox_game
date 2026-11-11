mod gpu_pressure;
mod materials;
mod simulation;
mod world;

use std::sync::Arc;
use std::time::Instant;

use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::WindowBuilder,
};

use materials::Material;
use materials::SubstanceId;
use simulation::falling_body::FallingBodyCellSpec;
use world::grid::Grid;

/// Rozmiar CAŁEGO świata w komórkach — teraz wyraźnie większy niż to, co
/// mieści się na ekranie naraz (duże płótno + kamera). Prawdziwie
/// nieskończone/dynamicznie ładowane płótno wymagałoby chunkowania — to
/// dosłownie treść kroku 9 (optymalizacja), więc na razie duży, ALE
/// skończony świat jako praktyczny krok pośredni, nie udawane "nieskończone".
const WORLD_W: usize = 480;
const WORLD_H: usize = 270;

/// Ile komórek świata mieści się na ekranie naraz — to jest rozmiar tekstury
/// i bufora RGBA, niezależny od WORLD_W/H. Kamera (camera_x/camera_y w main())
/// przesuwa, KTÓRY fragment świata renderujemy tym samym oknem.
const VIEWPORT_W: usize = 240;
const VIEWPORT_H: usize = 135;

/// Szerokość lewego panelu z menu materiałów i suwakami ustawień, w pikselach
/// logicznych okna. Świat renderuje się w pozostałej części okna (patrz
/// GpuState::render — dwa osobne `set_viewport`, jeden na panel, jeden na świat).
/// Szerokość lewego panelu z menu materiałów i suwakami ustawień. Traktowana
/// spójnie jako te same "surowe" jednostki, których używa okno (PhysicalPosition
/// z myszy, config.width z wgpu) — bez przeliczania scale_factor. To celowe
/// uproszczenie: gwarantuje, że rysowanie i testowanie kliknięć NIGDY się nie
/// rozjadą (jedna arytmetyka dla obu), kosztem tego, że panel może wyglądać
/// węziej w calach na ekranie hidpi. Naprawa tego to kwestia jednego mnożnika,
/// nie zmiany architektury.
const PANEL_WIDTH_PX: f32 = 138.0;
const SWATCH_SIZE_PX: f32 = 20.0;
const SWATCH_LEFT_PX: f32 = 6.0;
const LABEL_LEFT_PX: f32 = 30.0;
const SWATCH_ROW_HEIGHT: f32 = 24.0;
const SWATCH_TOP_PX: f32 = 10.0;
const SLIDER_HEIGHT_PX: f32 = 10.0;
const SLIDER_GAP_PX: f32 = 40.0; // includes label above track

const GRAVITY_MIN: f32 = 0.0;
const GRAVITY_MAX: f32 = 20.0;
const SIM_SPEED_MIN: f32 = 0.0;
const SIM_SPEED_MAX: f32 = 3.0;
const FLAME_TEMP_MIN: f32 = 600.0;
const FLAME_TEMP_MAX: f32 = 3000.0;

/// Wierzchołek dla płaskiego (bez tekstury) shadera UI: pozycja już w
/// pikselach fizycznych okna (przeliczana na NDC w push_rect), kolor wprost
/// z bufora.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UiVertex {
    position: [f32; 2],
    color: [f32; 4],
}

const MAX_UI_VERTICES: usize = 8192;

/// Geometria panelu — JEDNO źródło prawdy używane zarówno do rysowania, jak
/// i do testowania kliknięć (get_swatch_rects/get_slider_rects). Gdyby te
/// dwie rzeczy liczyły to osobno, łatwo byłoby je niechcący rozjechać
/// (klik trafiałby w inne miejsce niż to, co narysowane) — tak jak
/// PAINT_OPTIONS jest jedną listą napędzającą i rysowanie, i wybór klawiszem.
struct UiLayout;

impl UiLayout {
    fn swatch_rects() -> Vec<(f32, f32, f32, f32)> {
        (0..PAINT_OPTIONS.len())
            .map(|i| {
                let y = SWATCH_TOP_PX + i as f32 * SWATCH_ROW_HEIGHT;
                (SWATCH_LEFT_PX, y, SWATCH_SIZE_PX, SWATCH_SIZE_PX)
            })
            .collect()
    }

    fn sliders_top() -> f32 {
        SWATCH_TOP_PX + PAINT_OPTIONS.len() as f32 * SWATCH_ROW_HEIGHT + 8.0
    }

    fn slider_rect(index: usize) -> (f32, f32, f32, f32) {
        let margin = 6.0;
        // +14 leaves room for label drawn 14px above the track
        let y = Self::sliders_top() + index as f32 * (SLIDER_HEIGHT_PX + SLIDER_GAP_PX) + 14.0;
        (margin, y, PANEL_WIDTH_PX - 2.0 * margin, SLIDER_HEIGHT_PX)
    }

    fn gravity_paint_area_top() -> f32 {
        Self::sliders_top() + 3.0 * (SLIDER_HEIGHT_PX + SLIDER_GAP_PX) + 14.0 + 14.0
    }

    /// Mały kwadrat checkboxa "GRAVITY" (Faza 1 TODO obiektów
    /// grawitacyjnych) — zaznaczony/klikalny, etykieta rysowana osobno po
    /// prawej w `build_ui_vertices`.
    fn gravity_checkbox_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        (margin, Self::gravity_paint_area_top(), 16.0, 16.0)
    }

    /// Przycisk zatwierdzenia bufora rysowania w `FallingBody` (klawisz
    /// ENTER robi to samo) — widoczny tylko gdy tryb gravity jest włączony.
    fn gravity_confirm_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        let y = Self::gravity_paint_area_top() + 24.0;
        (margin, y, PANEL_WIDTH_PX - 2.0 * margin, 22.0)
    }

    /// Checkbox "SPIN" (Faza 2 TODO) — modyfikator: gdy zaznaczony razem z
    /// GRAVITY, zatwierdzenie tworzy obracającą się `RotatingBody` zamiast
    /// tylko-translacyjnej `FallingBody`. Widoczny tylko gdy GRAVITY jest
    /// włączony (bez sensu samodzielnie).
    fn spin_checkbox_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        let y = Self::gravity_confirm_rect().1 + 30.0;
        (margin, y, 16.0, 16.0)
    }
}

fn push_rect(
    vertices: &mut Vec<UiVertex>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [f32; 4],
    window_w: f32,
    window_h: f32,
) {
    let to_ndc = |px: f32, py: f32| -> [f32; 2] {
        [(px / window_w) * 2.0 - 1.0, 1.0 - (py / window_h) * 2.0]
    };
    let tl = to_ndc(x, y);
    let tr = to_ndc(x + w, y);
    let bl = to_ndc(x, y + h);
    let br = to_ndc(x + w, y + h);
    for p in [tl, tr, bl, tr, br, bl] {
        vertices.push(UiVertex { position: p, color });
    }
}

/// Minimalna czcionka 4×5 pikseli (4 szerokości, 5 wysokości), tylko
/// wielkie litery ASCII, cyfry i kilka symboli. Każdy znak: 5 bajtów (wiersze
/// od góry), każdy bajt: 4 bity (bity 3..0 = kolumny 0..3, MSB = lewa strona).
/// Czcionka wbudowana w kod — zero zewnętrznych zależności, zero pliku .ttf.
fn font_glyph(c: u8) -> [u8; 5] {
    match c {
        b' ' => [0x0, 0x0, 0x0, 0x0, 0x0],
        b'.' => [0x0, 0x0, 0x0, 0x3, 0x3],
        b'+' => [0x0, 0x2, 0x7, 0x2, 0x0],
        b'-' => [0x0, 0x0, 0x7, 0x0, 0x0],
        b'/' => [0x1, 0x2, 0x2, 0x4, 0x8],
        b'*' => [0x0, 0xA, 0x4, 0xA, 0x0],
        b'0' => [0x6, 0x9, 0x9, 0x9, 0x6],
        b'1' => [0x2, 0x6, 0x2, 0x2, 0x7],
        b'2' => [0x6, 0x1, 0x6, 0x8, 0xF],
        b'3' => [0xE, 0x1, 0x6, 0x1, 0xE],
        b'4' => [0x9, 0x9, 0xF, 0x1, 0x1],
        b'5' => [0xF, 0x8, 0xE, 0x1, 0xE],
        b'6' => [0x7, 0x8, 0xE, 0x9, 0x6],
        b'7' => [0xF, 0x1, 0x2, 0x2, 0x2],
        b'8' => [0x6, 0x9, 0x6, 0x9, 0x6],
        b'9' => [0x6, 0x9, 0x7, 0x1, 0x6],
        b'A' => [0x6, 0x9, 0xF, 0x9, 0x9],
        b'B' => [0xE, 0x9, 0xE, 0x9, 0xE],
        b'C' => [0x7, 0x8, 0x8, 0x8, 0x7],
        b'D' => [0xE, 0x9, 0x9, 0x9, 0xE],
        b'E' => [0xF, 0x8, 0xE, 0x8, 0xF],
        b'F' => [0xF, 0x8, 0xE, 0x8, 0x8],
        b'G' => [0x7, 0x8, 0xB, 0x9, 0x7],
        b'H' => [0x9, 0x9, 0xF, 0x9, 0x9],
        b'I' => [0x7, 0x2, 0x2, 0x2, 0x7],
        b'J' => [0x7, 0x2, 0x2, 0x9, 0x6],
        b'K' => [0x9, 0xA, 0xC, 0xA, 0x9],
        b'L' => [0x8, 0x8, 0x8, 0x8, 0xF],
        b'M' => [0x9, 0xF, 0xF, 0x9, 0x9],
        b'N' => [0x9, 0xD, 0xB, 0x9, 0x9],
        b'O' => [0x6, 0x9, 0x9, 0x9, 0x6],
        b'P' => [0xE, 0x9, 0xE, 0x8, 0x8],
        b'Q' => [0x6, 0x9, 0x9, 0xB, 0x7],
        b'R' => [0xE, 0x9, 0xE, 0xA, 0x9],
        b'S' => [0x7, 0x8, 0x6, 0x1, 0xE],
        b'T' => [0xF, 0x2, 0x2, 0x2, 0x2],
        b'U' => [0x9, 0x9, 0x9, 0x9, 0x6],
        b'V' => [0x9, 0x9, 0x9, 0x6, 0x2],
        b'W' => [0x9, 0x9, 0xF, 0xF, 0x9],
        b'X' => [0x9, 0x6, 0x6, 0x6, 0x9],
        b'Y' => [0x9, 0x6, 0x2, 0x2, 0x2],
        b'Z' => [0xF, 0x1, 0x6, 0x8, 0xF],
        _ => [0x5, 0xA, 0x5, 0xA, 0x5], // nieznany znak: szachownica
    }
}

/// Rysuje string (TYLKO wielkie litery i cyfry i symbole z font_glyph)
/// zaczynając od (x0, y0) pikselowo w oknie. Każdy piksel czcionki = scale×scale px.
fn draw_text(
    v: &mut Vec<UiVertex>,
    text: &[u8],
    x0: f32, y0: f32,
    scale: f32,
    color: [f32; 4],
    window_w: f32, window_h: f32,
) {
    let mut cx = x0;
    for &c in text {
        let glyph = font_glyph(c);
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..4u8 {
                if bits & (0x8 >> col) != 0 {
                    push_rect(v, cx + col as f32 * scale, y0 + row as f32 * scale,
                              scale, scale, color, window_w, window_h);
                }
            }
        }
        cx += 5.0 * scale; // 4px znak + 1px odstęp
    }
}

/// Sprawdza, czy kliknięcie trafiło w kafelek materiału albo w suwak, i od
/// razu stosuje efekt (wybór pędzla / nowa wartość suwaka na podstawie
/// pozycji kliknięcia w torze). Zwraca Some(indeks suwaka), jeśli trafiono
/// w suwak — main() zapamiętuje to jako "aktualnie przeciągany suwak", żeby
/// dalszy ruch myszy (bez puszczania przycisku) dalej go aktualizował.
/// Wynik kliknięcia w panel boczny — main() dopasowuje to do konkretnej
/// akcji (przeciąganie suwaka trwa przez kolejne ruchy myszy, toggle/commit
/// są jednorazowe).
enum PanelClick {
    None,
    Slider(usize),
    ToggleGravityPaint,
    ToggleSpinPaint,
    ConfirmGravityBody,
}

/// Sprawdza, czy kliknięcie trafiło w kafelek materiału, suwak, checkbox
/// "GRAVITY" albo przycisk zatwierdzenia, i od razu stosuje prosty efekt
/// (wybór pędzla / nowa wartość suwaka na podstawie pozycji kliknięcia w
/// torze) tam, gdzie da się to zrobić bez dostępu do reszty stanu main() —
/// toggle/confirm są sygnalizowane przez zwracaną wartość, main() robi
/// resztę (potrzebuje bufora rysowania, którego ta funkcja nie widzi).
fn handle_panel_click(
    cursor_x: f32,
    cursor_y: f32,
    brush: &mut Brush,
    grid: &mut Grid,
    sim_speed: &mut f32,
) -> PanelClick {
    for (i, (x, y, w, h)) in UiLayout::swatch_rects().iter().enumerate() {
        if cursor_x >= *x && cursor_x < x + w && cursor_y >= *y && cursor_y < y + h {
            brush.paint = PAINT_OPTIONS[i];
            return PanelClick::None;
        }
    }
    for slider_index in 0..2 {
        let (x, y, w, h) = UiLayout::slider_rect(slider_index);
        if cursor_x >= x && cursor_x < x + w && cursor_y >= y && cursor_y < y + h {
            apply_slider_value(slider_index, cursor_x, x, w, grid, sim_speed);
            return PanelClick::Slider(slider_index);
        }
    }
    let (cx, cy, cw, ch) = UiLayout::gravity_checkbox_rect();
    if cursor_x >= cx && cursor_x < cx + cw && cursor_y >= cy && cursor_y < cy + ch {
        return PanelClick::ToggleGravityPaint;
    }
    let (bx, by, bw, bh) = UiLayout::gravity_confirm_rect();
    if cursor_x >= bx && cursor_x < bx + bw && cursor_y >= by && cursor_y < by + bh {
        return PanelClick::ConfirmGravityBody;
    }
    let (sx, sy, sw, sh) = UiLayout::spin_checkbox_rect();
    if cursor_x >= sx && cursor_x < sx + sw && cursor_y >= sy && cursor_y < sy + sh {
        return PanelClick::ToggleSpinPaint;
    }
    PanelClick::None
}

/// Rysuje komórki wszystkich `RotatingBody` na już wyrenderowanym terenie.
/// Bez tego overlaya obracające się bryły byłyby całkowicie niewidoczne —
/// `RotatingBody` z założenia (Faza 2 TODO) nigdy nie trafia do
/// `grid.material`, którego jedyne dotąd używał `render_rgba_viewport`.
fn overlay_rotating_bodies(rgba_buf: &mut [u8], grid: &Grid, cam_x: isize, cam_y: isize) {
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
fn overlay_gravity_buffer_preview(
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
fn commit_gravity_buffer(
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

fn apply_slider_value(
    slider_index: usize,
    cursor_x: f32,
    track_x: f32,
    track_w: f32,
    grid: &mut Grid,
    sim_speed: &mut f32,
) {
    let t = ((cursor_x - track_x) / track_w).clamp(0.0, 1.0);
    match slider_index {
        0 => {
            grid.set_gravity(GRAVITY_MIN + t * (GRAVITY_MAX - GRAVITY_MIN));
            println!("grawitacja: {:.2} m/s²", grid.gravity_m_s2);
        }
        1 => {
            *sim_speed = SIM_SPEED_MIN + t * (SIM_SPEED_MAX - SIM_SPEED_MIN);
            println!("prędkość symulacji: {:.2}×", sim_speed);
        }
        2 => {
            grid.flame_target_k = FLAME_TEMP_MIN + t * (FLAME_TEMP_MAX - FLAME_TEMP_MIN);
            println!("temperatura ognia: {:.0} K", grid.flame_target_k);
        }
        _ => {}
    }
}

fn to_rgba_f32(c: [u8; 4]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0]
}

/// Buduje całą geometrię panelu na nowo co klatkę — tanie (garstka
/// prostokątów), i eliminuje wszelkie ryzyko niespójności między tym, co
/// narysowane, a bieżącym stanem (wybrany pędzel, grawitacja, prędkość).
fn build_ui_vertices(
    brush: &Brush,
    grid: &Grid,
    sim_speed: f32,
    gravity_paint_enabled: bool,
    gravity_buffer_len: usize,
    spin_paint_enabled: bool,
    window_w: f32,
    window_h: f32,
) -> Vec<UiVertex> {
    let mut v = Vec::with_capacity(MAX_UI_VERTICES);

    // Tło panelu
    push_rect(&mut v, 0.0, 0.0, PANEL_WIDTH_PX, window_h, [0.08, 0.09, 0.11, 1.0], window_w, window_h);

    // Kafelki materiałów + etykiety
    for (i, (x, y, w, h)) in UiLayout::swatch_rects().iter().enumerate() {
        let opt = PAINT_OPTIONS[i];
        // Obwódka zaznaczenia
        if brush.paint == opt {
            push_rect(&mut v, x - 2.0, y - 2.0, w + 4.0, h + 4.0, [1.0, 0.9, 0.2, 1.0], window_w, window_h);
        }
        push_rect(&mut v, *x, *y, *w, *h, to_rgba_f32(opt.swatch_color()), window_w, window_h);
        // Etykieta tekstowa po prawej od kafelka, wyśrodkowana pionowo
        let lx = LABEL_LEFT_PX;
        let ly = y + (h - 1.5 * 5.0) / 2.0; // 5 = wysokość czcionki w pikselach
        let lcolor = if brush.paint == opt {
            [1.0, 0.95, 0.6, 1.0]
        } else {
            [0.75, 0.80, 0.85, 1.0]
        };
        draw_text(&mut v, opt.label(), lx, ly, 1.5, lcolor, window_w, window_h);
    }

    // Suwaki z etykietami i wartościami
    let sliders: [(f32, f32, f32, &[u8]); 3] = [
        (grid.gravity_m_s2,   GRAVITY_MIN,   GRAVITY_MAX,   b"GRAVITY"),
        (sim_speed,           SIM_SPEED_MIN, SIM_SPEED_MAX, b"SPEED"),
        (grid.flame_target_k, FLAME_TEMP_MIN, FLAME_TEMP_MAX, b"FIRE T"),
    ];
    for (idx, (value, min, max, name)) in sliders.iter().enumerate() {
        let (x, y, w, h) = UiLayout::slider_rect(idx);
        // Etykieta nad torem
        draw_text(&mut v, name, x, y - 12.0, 1.5, [0.7, 0.8, 0.9, 1.0], window_w, window_h);
        // Tor suwaka (szary)
        push_rect(&mut v, x, y, w, h, [0.18, 0.18, 0.20, 1.0], window_w, window_h);
        // Wypełnienie (niebieskie, proporcjonalnie do wartości)
        let t = ((value - min) / (max - min)).clamp(0.0, 1.0);
        if t > 0.0 {
            push_rect(&mut v, x, y, w * t, h, [0.3, 0.6, 0.9, 1.0], window_w, window_h);
        }
        // Wartość liczbowa po prawej stronie toru (3 cyfry max)
        let val_str = format!("{:.1}", value);
        let vbytes = val_str.as_bytes();
        // Rysuj tylko cyfry i kropkę — niższe litery zastępujemy wielkimi
        let mut upper_buf = [0u8; 8];
        let mut ulen = 0usize;
        for &b in vbytes.iter().take(7) {
            upper_buf[ulen] = if b.is_ascii_lowercase() { b - 32 } else { b };
            ulen += 1;
        }
        draw_text(&mut v, &upper_buf[..ulen], x + w + 3.0, y, 1.5, [0.9, 0.9, 0.9, 1.0], window_w, window_h);
    }

    // Checkbox "GRAVITY" (Faza 1 TODO obiektów grawitacyjnych): gdy
    // zaznaczony, malowanie materiałem NIE pisze od razu do świata — zbiera
    // się w buforze, dopóki nie zatwierdzone przyciskiem/ENTER (patrz
    // main() i komentarz przy PanelClick::ConfirmGravityBody).
    {
        let (x, y, w, h) = UiLayout::gravity_checkbox_rect();
        push_rect(&mut v, x, y, w, h, [0.18, 0.18, 0.20, 1.0], window_w, window_h);
        if gravity_paint_enabled {
            push_rect(&mut v, x + 3.0, y + 3.0, w - 6.0, h - 6.0, [0.3, 0.9, 0.4, 1.0], window_w, window_h);
        }
        draw_text(&mut v, b"GRAVITY - G", x + w + 6.0, y + 3.0, 1.3,
            [0.75, 0.80, 0.85, 1.0], window_w, window_h);
    }

    // Przycisk zatwierdzenia — widoczny tylko gdy tryb gravity jest
    // włączony; podświetlony na zielono, gdy jest coś do zatwierdzenia.
    if gravity_paint_enabled {
        let (x, y, w, h) = UiLayout::gravity_confirm_rect();
        let color = if gravity_buffer_len > 0 { [0.25, 0.55, 0.30, 1.0] } else { [0.20, 0.22, 0.24, 1.0] };
        push_rect(&mut v, x, y, w, h, color, window_w, window_h);
        let label: &[u8] = if gravity_buffer_len > 0 { b"DROP IT - ENTER" } else { b"DRAW SOMETHING" };
        draw_text(&mut v, label, x + 4.0, y + 4.0, 1.3, [0.95, 0.97, 0.95, 1.0], window_w, window_h);

        // Checkbox "SPIN" — modyfikator: obracająca się RotatingBody
        // zamiast tylko-translacyjnej FallingBody (Faza 2 TODO).
        let (sx, sy, sw, sh) = UiLayout::spin_checkbox_rect();
        push_rect(&mut v, sx, sy, sw, sh, [0.18, 0.18, 0.20, 1.0], window_w, window_h);
        if spin_paint_enabled {
            push_rect(&mut v, sx + 3.0, sy + 3.0, sw - 6.0, sh - 6.0, [0.35, 0.55, 0.95, 1.0], window_w, window_h);
        }
        draw_text(&mut v, b"SPIN - T", sx + sw + 6.0, sy + 3.0, 1.3,
            [0.75, 0.80, 0.85, 1.0], window_w, window_h);
    }

    v
}

/// Krok symulacji jest stały i niezależny od klatek renderu (accumulator pattern).
/// To ta sama zasada, którą docelowo będzie używać sub-krokowanie chemii/entalpii —
/// tu na razie napędza tylko grawitację, ale szkielet zostaje ten sam.
const SIM_HZ: f64 = 60.0;
const SIM_DT: f64 = 1.0 / SIM_HZ;
/// Maksymalna liczba ticków fizyki liczonych w jednej klatce (patrz pętla
/// w `RedrawRequested`). Przy wolniejszej fizyce gra zwalnia zamiast zamarzać.
const MAX_TICKS_PER_FRAME: u32 = 4;

/// Temperatura "iskry" narzucanej pędzlem grzewczym (PPM) — powyżej progu
/// zapłonu drewna (600K), więc trafienie w drewno faktycznie je zapala.
const SPARK_TEMPERATURE: f32 = 1400.0;

/// Parametry impulsu fali uderzeniowej (środkowy przycisk myszy). Promień
/// niezależny od promienia pędzla malowania — wybuch to inna skala niż
/// stawianie pojedynczych komórek materiału.
const SHOCKWAVE_RADIUS_CELLS: isize = 14;
const SHOCKWAVE_PEAK_VELOCITY_M_S: f32 = 8000.0;

/// Co aktualnie stawia pędzel. Materiał to zwykłe malowanie (jak od kroku 1);
/// mieszaniny to krok 7 — ten sam Material::Water pod spodem, inny skład.
#[derive(Clone, Copy, PartialEq)]
enum PaintKind {
    Material(Material),
    Mash,
    PureEthanol,
    PressureAdd,
    PressureRemove,
    PumpPlace,
}

impl PaintKind {
    fn swatch_color(self) -> [u8; 4] {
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

    fn label(self) -> &'static [u8] {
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

const PAINT_OPTIONS: [PaintKind; 20] = [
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

struct Brush {
    paint: PaintKind,
    radius: isize,
    /// Kierunek pompy: 0=prawo 1=lewo 2=dół 3=góra. Cyklowane klawiszem R.
    pump_dir: u8,
}

struct GpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    world_texture: wgpu::Texture,
    ui_pipeline: wgpu::RenderPipeline,
    ui_vertex_buffer: wgpu::Buffer,
}

impl GpuState {
    async fn new(window: Arc<winit::window::Window>) -> Self {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance
            .create_surface(window.clone())
            .expect("nie udało się utworzyć surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("brak kompatybilnego adaptera GPU");

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("device"),
                    required_features: wgpu::Features::empty(),
                    // Podniesione z downlevel_webgl2_defaults() -> downlevel_defaults():
                    // WebGL2 (a więc i ten profil) NIE wspiera compute shaderów
                    // wcale (limity compute są tam wyzerowane) -- potrzebne dla
                    // Fazy 4 (solver ciśnienia na GPU, patrz gpu_pressure.rs).
                    // downlevel_defaults() to następny, wciąż szeroko kompatybilny
                    // stopień (starsze/zintegrowane GPU), nie pełne
                    // wgpu::Limits::default() (który zakłada nowocześniejszy sprzęt).
                    // RYZYKO (niezweryfikowane w tym środowisku): to zmienia
                    // wymagania dla urządzenia używanego przez CAŁĄ grę, nie tylko
                    // nową funkcję -- jeśli jakiś naprawdę stary/nietypowy GPU nie
                    // udźwignie nawet downlevel_defaults(), gra mogłaby przestać
                    // się uruchamiać w ogóle, nie tylko stracić GPU-solver.
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                },
                None,
            )
            .await
            .expect("nie udało się utworzyć device/queue");

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let world_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world_texture"),
            size: wgpu::Extent3d {
                width: VIEWPORT_W as u32,
                height: VIEWPORT_H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let world_view = world_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&world_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        // Drugi, prostszy pipeline: płaskie kolorowe prostokąty dla panelu
        // menu/suwaków (krok "stabilność i UI") — bez tekstur, wierzchołki
        // niosą kolor wprost. Pozycje wchodzą już jako NDC (main.rs przelicza
        // z pikseli okna przed wysłaniem), więc shader jest bardzo prosty.
        let ui_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ui.wgsl").into()),
        });
        let ui_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui_pipeline_layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let ui_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UiVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
        };
        let ui_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui_pipeline"),
            layout: Some(&ui_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ui_shader,
                entry_point: "vs_main",
                buffers: &[ui_vertex_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ui_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });
        let ui_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_vertex_buffer"),
            size: (MAX_UI_VERTICES * std::mem::size_of::<UiVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group,
            world_texture,
            ui_pipeline,
            ui_vertex_buffer,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    fn upload_world(&self, rgba: &[u8]) {
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.world_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * VIEWPORT_W as u32),
                rows_per_image: Some(VIEWPORT_H as u32),
            },
            wgpu::Extent3d {
                width: VIEWPORT_W as u32,
                height: VIEWPORT_H as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn upload_ui(&self, vertices: &[UiVertex]) {
        if vertices.is_empty() {
            return;
        }
        self.queue
            .write_buffer(&self.ui_vertex_buffer, 0, bytemuck::cast_slice(vertices));
    }

    fn render(&self, panel_width_physical: f32, ui_vertex_count: u32) -> Result<(), wgpu::SurfaceError> {
        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // Świat: ograniczony do prawej części okna, po prawej od panelu.
            let world_w = (self.config.width as f32 - panel_width_physical).max(1.0);
            pass.set_viewport(panel_width_physical, 0.0, world_w, self.config.height as f32, 0.0, 1.0);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);

            // Panel: rysowany na PEŁNYM oknie (nie zawężony viewportem) —
            // wierzchołki UI same mają współrzędne NDC policzone tak, że
            // mieszczą się w lewym pasku (patrz push_rect w main.rs), więc
            // osobny viewport nie jest tu potrzebny.
            if ui_vertex_count > 0 {
                pass.set_viewport(0.0, 0.0, self.config.width as f32, self.config.height as f32, 0.0, 1.0);
                pass.set_pipeline(&self.ui_pipeline);
                pass.set_vertex_buffer(0, self.ui_vertex_buffer.slice(..));
                pass.draw(0..ui_vertex_count, 0..1);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("sandbox — krok 8+: kamera, menu, nowe materiały")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0))
            .build(&event_loop)
            .unwrap(),
    );

    let mut gpu = pollster::block_on(GpuState::new(window.clone()));

    let mut grid = Grid::new(WORLD_W, WORLD_H);
    for x in 0..WORLD_W {
        grid.set_material(x, WORLD_H - 1, Material::Wall);
    }

    // Zautomatyzowana bimbrownia w lewym dolnym rogu (test integracyjny, krok 8)
    const STILL_X: usize = 20;
    const STILL_Y: usize = WORLD_H - 4;
    for dx in 0..6 {
        grid.set_material(STILL_X + dx, STILL_Y, Material::Wall);
    }
    grid.paint_liquid_mixture(
        (STILL_X + 3) as isize,
        (STILL_Y - 1) as isize,
        2,
        materials::composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol),
    );
    grid.add_automation_rule(simulation::automation::AutomationRule {
        sensor: simulation::automation::Sensor::Temperature { x: STILL_X + 3, y: STILL_Y - 1 },
        threshold: 368.0,
        mode: simulation::automation::ThresholdMode::ActivateBelow,
        actuator: simulation::automation::Actuator::Heater {
            x: STILL_X + 3,
            y: STILL_Y - 1,
            radius: 2,
            power_watts: 6000.0,
        },
    });

    // Bufor widoku (nie całego świata) — VIEWPORT_W × VIEWPORT_H komórek.
    let mut rgba_buf = vec![0u8; VIEWPORT_W * VIEWPORT_H * 4];

    let mut brush = Brush { paint: PaintKind::Material(Material::Sand), radius: 3, pump_dir: 0 };
    let mut mouse_down = false;
    let mut heat_brush_down = false;
    let mut cursor_pos = PhysicalPosition::new(0.0f64, 0.0f64);
    // Kamera w jednostkach komórek świata — przesunięcie lewego górnego rogu
    // widocznego obszaru względem (0,0) świata.
    let mut cam_x: isize = 0;
    let mut cam_y: isize = 0;
    // Który suwak jest aktualnie przeciągany (Some(index)) — potrzebne, żeby
    // ruch myszy między klatkamipodczas trzymania LPM na suwaku nadal go
    // aktualizował, nawet jeśli kursor lekko wyjdzie poza tor.
    let mut dragging_slider: Option<usize> = None;
    let mut sim_speed = 1.0f32;
    // Faza 1 (TODO obiektów grawitacyjnych): checkbox "gravity" i bufor
    // rysowania. Gdy włączony, PaintKind::Material NIE pisze od razu do
    // grid.material — zbiera się tu (ostatni zapis wygrywa przy nakładaniu
    // się kliknięć w tej samej komórce, dokładnie jak w TODO), dopóki nie
    // zatwierdzone (checkbox przycisk/ENTER) w Grid::spawn_falling_body.
    // Klucz to pozycja W ŚWIECIE (nie względna) — przeliczenie na
    // przesunięcia względem kotwicy dzieje się dopiero przy zatwierdzeniu.
    let mut gravity_paint_enabled = false;
    let mut gravity_buffer: std::collections::HashMap<(i32, i32), (Material, f32, f32)> =
        std::collections::HashMap::new();
    // "SPIN" (T): modyfikator checkboxa gravity — gdy włączony, zatwierdzenie
    // (ENTER/przycisk) tworzy RotatingBody (swobodna rotacja, Faza 2 TODO)
    // zamiast FallingBody (tylko translacja, Faza 1). Bez wpływu, jeśli
    // gravity_paint_enabled jest wyłączony.
    let mut spin_paint_enabled = false;

    // Faza 4 (TODO): solver ciśnienia na GPU. Matematyka zweryfikowana
    // (parity check potwierdził zgodność z CPU co do ~1e-6 Pa) — patrz
    // gpu_pressure.rs. Domyślnie WYŁĄCZONE; CPU (grid.step_pressure) zostaje
    // ścieżką domyślną. Tworzony leniwie (dopiero przy pierwszym włączeniu),
    // żeby błąd w shaderze nie psuł zwykłego uruchomienia gry. Potokowany
    // (1 tick opóźnienia) — patrz komentarz modułu w gpu_pressure.rs, naprawa
    // zgłoszonego blokowania się CPU/GPU nawzajem. `gpu_pressure_parity_check`:
    // gdy włączony RAZEM z GPU, liczy TAKŻE referencyjny wynik CPU i loguje różnicę —
    // WŁĄCZ TO PRZED zaufaniem wynikom GPU.
    let mut gpu_pressure_enabled = false;
    let mut gpu_pressure_parity_check = false;
    let mut gpu_pressure_solver: Option<gpu_pressure::GpuPressureSolver> = None;

    let mut last_frame = Instant::now();
    let mut sim_accumulator = 0.0f64;
    let mut perf_log_counter: u32 = 0;

    event_loop
        .run(move |event, elwt| {
            elwt.set_control_flow(ControlFlow::Poll);

            if let Event::WindowEvent { event, window_id } = event {
                if window_id != window.id() {
                    return;
                }
                match event {
                    WindowEvent::CloseRequested => elwt.exit(),
                    WindowEvent::Resized(size) => gpu.resize(size.width, size.height),
                    WindowEvent::CursorMoved { position, .. } => {
                        cursor_pos = position;
                        // Suwak w trakcie przeciągania: aktualizuj wartość na każdy
                        // ruch myszy, nie tylko na naciśnięcie — to standardowe
                        // zachowanie suwaków.
                        if mouse_down {
                            if let Some(si) = dragging_slider {
                                let (x, _, w, _) = UiLayout::slider_rect(si);
                                apply_slider_value(si, cursor_pos.x as f32, x, w, &mut grid, &mut sim_speed);
                            }
                        }
                    }
                    WindowEvent::MouseInput { state, button, .. } => match button {
                        MouseButton::Left => {
                            mouse_down = state == ElementState::Pressed;
                            if mouse_down {
                                let cx = cursor_pos.x as f32;
                                let cy = cursor_pos.y as f32;
                                if cx < PANEL_WIDTH_PX {
                                    // Klik w panel — test kafelków, suwaków, checkboxa i przycisku.
                                    match handle_panel_click(cx, cy, &mut brush, &mut grid, &mut sim_speed) {
                                        PanelClick::Slider(i) => dragging_slider = Some(i),
                                        PanelClick::None => dragging_slider = None,
                                        PanelClick::ToggleGravityPaint => {
                                            dragging_slider = None;
                                            gravity_paint_enabled = !gravity_paint_enabled;
                                            if !gravity_paint_enabled {
                                                // Wyłączenie checkboxa PRZED zatwierdzeniem porzuca
                                                // narysowany kształt — zgodne z tym, że to wciąż
                                                // "sesja rysowania", nie coś już zapisanego.
                                                gravity_buffer.clear();
                                            }
                                            println!("gravity paint: {}", if gravity_paint_enabled { "ON" } else { "OFF" });
                                        }
                                        PanelClick::ToggleSpinPaint => {
                                            dragging_slider = None;
                                            spin_paint_enabled = !spin_paint_enabled;
                                            println!("spin (rotacja): {}", if spin_paint_enabled { "ON" } else { "OFF" });
                                        }
                                        PanelClick::ConfirmGravityBody => {
                                            dragging_slider = None;
                                            commit_gravity_buffer(&mut grid, &mut gravity_buffer, spin_paint_enabled);
                                        }
                                    }
                                } else {
                                    dragging_slider = None;
                                }
                            } else {
                                dragging_slider = None;
                            }
                        }
                        MouseButton::Right => heat_brush_down = state == ElementState::Pressed,
                        MouseButton::Middle => {
                            if state == ElementState::Pressed {
                                if let Some((gx, gy)) = cursor_to_world(
                                    cursor_pos.x as f32, cursor_pos.y as f32,
                                    gpu.config.width as f32, gpu.config.height as f32,
                                    cam_x, cam_y,
                                ) {
                                    grid.inject_shockwave(gx, gy, SHOCKWAVE_RADIUS_CELLS, SHOCKWAVE_PEAK_VELOCITY_M_S);
                                }
                            }
                        }
                        _ => {}
                    },
                    WindowEvent::KeyboardInput { event, .. } => {
                        if event.state == ElementState::Pressed {
                            if let PhysicalKey::Code(code) = event.physical_key {
                                match code {
                                    KeyCode::Digit1 => brush.paint = PaintKind::Material(Material::Sand),
                                    KeyCode::Digit2 => brush.paint = PaintKind::Material(Material::Water),
                                    KeyCode::Digit3 => brush.paint = PaintKind::Material(Material::Wall),
                                    KeyCode::Digit4 => brush.paint = PaintKind::Material(Material::Wood),
                                    KeyCode::Digit5 => brush.paint = PaintKind::Mash,
                                    KeyCode::Digit6 => brush.paint = PaintKind::PureEthanol,
                                    KeyCode::Digit7 => brush.paint = PaintKind::Material(Material::Iron),
                                    KeyCode::Digit8 => brush.paint = PaintKind::Material(Material::Copper),
                                    KeyCode::Digit9 => brush.paint = PaintKind::Material(Material::Rubble),
                                    KeyCode::KeyP => {
                                        brush.paint = if brush.paint == PaintKind::PressureAdd {
                                            PaintKind::PressureRemove
                                        } else {
                                            PaintKind::PressureAdd
                                        };
                                    }
                                    // R — obróć kierunek pompy (0→1→2→3→0)
                                    KeyCode::KeyR => {
                                        brush.pump_dir = (brush.pump_dir + 1) % 4;
                                        brush.paint = PaintKind::PumpPlace;
                                        let dir_name = ["PRAWO","LEWO","DÓŁ","GÓRA"][brush.pump_dir as usize];
                                        println!("pompa: {dir_name}");
                                    }
                                    KeyCode::Digit0 => brush.paint = PaintKind::Material(Material::Empty),
                                    // U — Faza 4 TODO, solver ciśnienia na GPU (matematyka
                                    // zweryfikowana, patrz gpu_pressure.rs). I — tryb porównania z CPU.
                                    KeyCode::KeyU => {
                                        gpu_pressure_enabled = !gpu_pressure_enabled;
                                        if gpu_pressure_enabled && gpu_pressure_solver.is_none() {
                                            println!("GPU pressure: tworzenie zasobów GPU (pierwsze włączenie)...");
                                            gpu_pressure_solver = Some(gpu_pressure::GpuPressureSolver::new(
                                                &gpu.device, WORLD_W, WORLD_H,
                                            ));
                                            println!("GPU pressure: zasoby utworzone.");
                                        }
                                        println!(
                                            "GPU pressure: {} (potokowany, 1 tick opóźnienia — I dla porównania z CPU)",
                                            if gpu_pressure_enabled { "ON" } else { "OFF" }
                                        );
                                    }
                                    KeyCode::KeyI => {
                                        gpu_pressure_parity_check = !gpu_pressure_parity_check;
                                        println!(
                                            "GPU/CPU parity check: {}",
                                            if gpu_pressure_parity_check { "ON" } else { "OFF" }
                                        );
                                    }
                                    // T — checkbox "SPIN" (Faza 2 TODO): modyfikator gravity,
                                    // patrz komentarz przy deklaracji spin_paint_enabled.
                                    KeyCode::KeyT => {
                                        spin_paint_enabled = !spin_paint_enabled;
                                        println!("spin (rotacja): {}", if spin_paint_enabled { "ON" } else { "OFF" });
                                    }
                                    // G — checkbox "gravity" (Faza 1 TODO), ENTER — zatwierdź bufor.
                                    KeyCode::KeyG => {
                                        gravity_paint_enabled = !gravity_paint_enabled;
                                        if !gravity_paint_enabled {
                                            gravity_buffer.clear();
                                        }
                                        println!("gravity paint: {}", if gravity_paint_enabled { "ON" } else { "OFF" });
                                    }
                                    KeyCode::Enter if gravity_paint_enabled => {
                                        commit_gravity_buffer(&mut grid, &mut gravity_buffer, spin_paint_enabled);
                                    }
                                    KeyCode::BracketLeft  => brush.radius = (brush.radius - 1).max(1),
                                    KeyCode::BracketRight => brush.radius = (brush.radius + 1).min(30),
                                    // Kamera — WASD lub strzałki. Krok = 8 komórek na
                                    // naciśnięcie klawisza, przyciśnięcie i trzymanie
                                    // jest obsługiwane przez powtarzanie zdarzeń systemu
                                    // operacyjnego (KeyboardInput z repeat=true).
                                    KeyCode::KeyW | KeyCode::ArrowUp    => cam_y = (cam_y - 8).max(0),
                                    KeyCode::KeyS | KeyCode::ArrowDown  => cam_y = (cam_y + 8).min((WORLD_H - VIEWPORT_H) as isize),
                                    KeyCode::KeyA | KeyCode::ArrowLeft  => cam_x = (cam_x - 8).max(0),
                                    KeyCode::KeyD | KeyCode::ArrowRight => cam_x = (cam_x + 8).min((WORLD_W - VIEWPORT_W) as isize),
                                    KeyCode::Home => { cam_x = 0; cam_y = 0; }
                                    KeyCode::End  => { cam_x = (WORLD_W - VIEWPORT_W) as isize; cam_y = (WORLD_H - VIEWPORT_H) as isize; }
                                    KeyCode::PageDown => {
                                        grid.set_ambient_pressure(grid.ambient_pressure_pa - 2000.0);
                                        println!("ciśnienie otoczenia: {:.0} Pa", grid.ambient_pressure_pa);
                                    }
                                    KeyCode::PageUp => {
                                        grid.set_ambient_pressure(grid.ambient_pressure_pa + 2000.0);
                                        println!("ciśnienie otoczenia: {:.0} Pa", grid.ambient_pressure_pa);
                                    }
                                    KeyCode::Escape => elwt.exit(),
                                    _ => {}
                                }
                            }
                        }
                    }
                    WindowEvent::RedrawRequested => {
                        let now = Instant::now();
                        let frame_dt = (now - last_frame).as_secs_f64();
                        last_frame = now;
                        sim_accumulator += (frame_dt * sim_speed as f64).min(0.5);

                        // Malowanie — tylko jeśli kursor jest PO PRAWEJ od panelu
                        // i nie przeciągamy suwaka.
                        if (mouse_down || heat_brush_down) && dragging_slider.is_none() {
                            let cx = cursor_pos.x as f32;
                            let cy = cursor_pos.y as f32;
                            if cx >= PANEL_WIDTH_PX {
                                if let Some((gx, gy)) = cursor_to_world(
                                    cx, cy,
                                    gpu.config.width as f32, gpu.config.height as f32,
                                    cam_x, cam_y,
                                ) {
                                    if mouse_down {
                                        match brush.paint {
                                            PaintKind::Material(m) => {
                                                if gravity_paint_enabled {
                                                    // Bufor, NIE grid.material -- patrz komentarz
                                                    // przy deklaracji gravity_buffer i TODO Fazy 1
                                                    // ("rysowanie NIE pisze bezpośrednio do
                                                    // grid.material"). Ten sam krąg co paint_circle,
                                                    // żeby zachowanie pędzla było identyczne.
                                                    let temperature = match m {
                                                        Material::Ice => 273.0,
                                                        Material::LiquidNitrogen => 77.0,
                                                        _ => materials::AMBIENT_TEMPERATURE,
                                                    };
                                                    let fuel_fraction =
                                                        if materials::properties(m).flammable { 1.0 } else { 0.0 };
                                                    let r = brush.radius;
                                                    for dy in -r..=r {
                                                        for dx in -r..=r {
                                                            if dx * dx + dy * dy > r * r { continue; }
                                                            let x = gx + dx;
                                                            let y = gy + dy;
                                                            if x >= 0 && y >= 0
                                                                && (x as usize) < grid.width
                                                                && (y as usize) < grid.height
                                                            {
                                                                gravity_buffer.insert(
                                                                    (x as i32, y as i32),
                                                                    (m, temperature, fuel_fraction),
                                                                );
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    grid.paint_circle(gx, gy, brush.radius, m);
                                                }
                                            }
                                            PaintKind::Mash => grid.paint_liquid_mixture(
                                                gx, gy, brush.radius,
                                                materials::composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol),
                                            ),
                                            PaintKind::PureEthanol => grid.paint_liquid_mixture(
                                                gx, gy, brush.radius,
                                                materials::composition::pure(SubstanceId::Ethanol),
                                            ),
                                            PaintKind::PressureAdd => {
                                                grid.inject_pressure_delta(gx, gy, brush.radius as isize, true);
                                            }
                                            PaintKind::PressureRemove => {
                                                grid.inject_pressure_delta(gx, gy, brush.radius as isize, false);
                                            }
                                            PaintKind::PumpPlace => {
                                                grid.paint_circle(gx, gy, brush.radius, Material::Pump);
                                                // Ustaw kierunek dla wszystkich właśnie postawionych komórek pompy
                                                let r = brush.radius;
                                                for dy in -r..=r {
                                                    for dx in -r..=r {
                                                        if dx*dx + dy*dy <= r*r {
                                                            let px = gx + dx;
                                                            let py = gy + dy;
                                                            if px >= 0 && py >= 0 && (px as usize) < grid.width && (py as usize) < grid.height {
                                                                grid.set_pump_direction(px as usize, py as usize, brush.pump_dir);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if heat_brush_down {
                                        grid.heat_circle(gx, gy, brush.radius, SPARK_TEMPERATURE);
                                    }
                                }
                            }
                        }

                        // Ochrona przed "spiralą śmierci": gdy tick fizyki trwa
                        // dłużej niż SIM_DT, akumulator rósłby z klatki na klatkę
                        // i każda klatka liczyłaby coraz więcej ticków (aż do
                        // zamrożenia gry). Ograniczamy liczbę ticków na klatkę i
                        // odrzucamy nadmiar — symulacja zwalnia zamiast się zawieszać.
                        let mut ticks_this_frame = 0u32;
                        while sim_accumulator >= SIM_DT && ticks_this_frame < MAX_TICKS_PER_FRAME {
                            ticks_this_frame += 1;
                            let tick_start = Instant::now();
                            grid.begin_tick();
                            grid.step_heat_and_combustion(SIM_DT as f32);
                            grid.step_radiation(SIM_DT as f32);
                            if gpu_pressure_enabled {
                                if let Some(solver) = gpu_pressure_solver.as_mut() {
                                    let parity = gpu_pressure_parity_check;
                                    grid.step_pressure_gpu(SIM_DT as f32, |div, kind, init, w, h, coeff| {
                                        solver.solve(&gpu.device, &gpu.queue, div, kind, init, w, h, coeff, parity)
                                    });
                                } else {
                                    grid.step_pressure(SIM_DT as f32);
                                }
                            } else {
                                grid.step_pressure(SIM_DT as f32);
                            }
                            grid.step_phase_transitions();
                            grid.step_destruction();
                            // Faza 1 (TODO obiektów grawitacyjnych): PRZED gravity_liquid/
                            // gravity_solid — patrz komentarz przy Grid::step_falling_bodies
                            // w grid.rs (falling_body_mask musi być świeży dla tamtych kroków,
                            // a woda wyparta w tym ticku ma szansę zacząć się rozchodzić od razu).
                            grid.step_falling_bodies(SIM_DT as f32);
                            // Faza 3 (TODO): jointy PRZED RotatingBody -- ciała
                            // z jointem mają pozycję w 100% wyznaczoną
                            // geometrycznie tutaj, step_rotating_bodies later
                            // tylko je pomija (patrz simulation::joints).
                            grid.step_joints(SIM_DT as f32);
                            // Faza 2 (TODO): RotatingBody. Kolejność względem
                            // step_falling_bodies nie jest krytyczna (nie ma
                            // jeszcze kolizji między nimi nawzajem), ale
                            // stawiamy zaraz obok dla czytelności — oba to
                            // "obiekty grawitacyjne" z tego samego planu.
                            grid.step_rotating_bodies(SIM_DT as f32);
                            for _ in 0..3 { grid.step_gravity_liquid(); }
                            grid.step_liquid_pressure_equalize();
                            grid.step_gravity_solid();
                            grid.step_gas_ca();
                            grid.step_pumps();
                            grid.step_automation(SIM_DT as f32);
                            grid.end_tick();
                            sim_accumulator -= SIM_DT;

                            // Diagnostyka dirty-chunk trackingu (krok 9 roadmapy) —
                            // co ~2s wypisuje na stderr, ile chunków świata faktycznie
                            // przetwarza silnik i ile trwał ten tick. Nie wpływa na
                            // rozgrywkę, tylko na konsolę (RUST_LOG/println nie koliduje
                            // z oknem wgpu). Usuń tę sekcję, jeśli przeszkadza w logach.
                            perf_log_counter += 1;
                            if perf_log_counter >= 120 {
                                perf_log_counter = 0;
                                let (active, total) = grid.active_chunk_stats();
                                eprintln!(
                                    "[perf] tick={:.2}ms  chunks aktywne={}/{} ({:.0}%)",
                                    tick_start.elapsed().as_secs_f64() * 1000.0,
                                    active,
                                    total,
                                    100.0 * active as f64 / total as f64,
                                );
                            }
                        }
                        if ticks_this_frame == MAX_TICKS_PER_FRAME {
                            sim_accumulator = sim_accumulator.min(SIM_DT);
                        }

                        grid.render_rgba_viewport(&mut rgba_buf, cam_x as usize, cam_y as usize, VIEWPORT_W, VIEWPORT_H);
                        overlay_rotating_bodies(&mut rgba_buf, &grid, cam_x, cam_y);
                        if gravity_paint_enabled && !gravity_buffer.is_empty() {
                            overlay_gravity_buffer_preview(&mut rgba_buf, &gravity_buffer, cam_x, cam_y);
                        }
                        gpu.upload_world(&rgba_buf);

                        let ww = gpu.config.width as f32;
                        let wh = gpu.config.height as f32;
                        let ui_verts = build_ui_vertices(
                            &brush, &grid, sim_speed,
                            gravity_paint_enabled, gravity_buffer.len(), spin_paint_enabled,
                            ww, wh,
                        );
                        gpu.upload_ui(&ui_verts);

                        match gpu.render(PANEL_WIDTH_PX, ui_verts.len() as u32) {
                            Ok(_) => {}
                            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                                gpu.resize(gpu.config.width, gpu.config.height)
                            }
                            Err(wgpu::SurfaceError::OutOfMemory) => elwt.exit(),
                            Err(e) => eprintln!("błąd renderu: {e:?}"),
                        }

                        window.request_redraw();
                    }
                    _ => {}
                }
            }
        })
        .unwrap();
}

/// Przelicza pozycję kursora (fizyczne piksele okna) na współrzędne komórki
/// świata z uwzględnieniem kamery i panelu. Zwraca None, gdy kursor jest w
/// panelu lub poza granicami świata.
fn cursor_to_world(
    cursor_x: f32,
    cursor_y: f32,
    window_w: f32,
    window_h: f32,
    cam_x: isize,
    cam_y: isize,
) -> Option<(isize, isize)> {
    let viewport_w = window_w - PANEL_WIDTH_PX;
    if viewport_w <= 0.0 || cursor_x < PANEL_WIDTH_PX {
        return None;
    }
    let rel_x = cursor_x - PANEL_WIDTH_PX;
    let gx = cam_x + (rel_x / viewport_w * VIEWPORT_W as f32) as isize;
    let gy = cam_y + (cursor_y / window_h * VIEWPORT_H as f32) as isize;
    if gx < 0 || gy < 0 || gx as usize >= WORLD_W || gy as usize >= WORLD_H {
        return None;
    }
    Some((gx, gy))
}

