//! Panel boczny: layout, czcionka bitmapowa, geometria UI, kliknięcia i suwaki.

use super::*;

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
pub(crate) const PANEL_WIDTH_PX: f32 = 138.0;
pub(crate) const SWATCH_SIZE_PX: f32 = 20.0;
pub(crate) const SWATCH_LEFT_PX: f32 = 6.0;
pub(crate) const LABEL_LEFT_PX: f32 = 30.0;
pub(crate) const SWATCH_ROW_HEIGHT: f32 = 24.0;
pub(crate) const SWATCH_TOP_PX: f32 = 10.0;
pub(crate) const SLIDER_HEIGHT_PX: f32 = 10.0;
pub(crate) const SLIDER_GAP_PX: f32 = 40.0; // includes label above track

pub(crate) const GRAVITY_MIN: f32 = 0.0;
pub(crate) const GRAVITY_MAX: f32 = 20.0;
pub(crate) const SIM_SPEED_MIN: f32 = 0.0;
pub(crate) const SIM_SPEED_MAX: f32 = 3.0;
pub(crate) const FLAME_TEMP_MIN: f32 = 600.0;
pub(crate) const FLAME_TEMP_MAX: f32 = 3000.0;

/// Wierzchołek dla płaskiego (bez tekstury) shadera UI: pozycja już w
/// pikselach fizycznych okna (przeliczana na NDC w push_rect), kolor wprost
/// z bufora.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct UiVertex {
    pub(crate) position: [f32; 2],
    pub(crate) color: [f32; 4],
}

pub(crate) const MAX_UI_VERTICES: usize = 8192;

/// Geometria panelu — JEDNO źródło prawdy używane zarówno do rysowania, jak
/// i do testowania kliknięć (get_swatch_rects/get_slider_rects). Gdyby te
/// dwie rzeczy liczyły to osobno, łatwo byłoby je niechcący rozjechać
/// (klik trafiałby w inne miejsce niż to, co narysowane) — tak jak
/// PAINT_OPTIONS jest jedną listą napędzającą i rysowanie, i wybór klawiszem.
pub(crate) struct UiLayout;

impl UiLayout {
    pub(crate) fn swatch_rects() -> Vec<(f32, f32, f32, f32)> {
        (0..PAINT_OPTIONS.len())
            .map(|i| {
                let y = SWATCH_TOP_PX + i as f32 * SWATCH_ROW_HEIGHT;
                (SWATCH_LEFT_PX, y, SWATCH_SIZE_PX, SWATCH_SIZE_PX)
            })
            .collect()
    }

    pub(crate) fn sliders_top() -> f32 {
        SWATCH_TOP_PX + PAINT_OPTIONS.len() as f32 * SWATCH_ROW_HEIGHT + 8.0
    }

    pub(crate) fn slider_rect(index: usize) -> (f32, f32, f32, f32) {
        let margin = 6.0;
        // +14 leaves room for label drawn 14px above the track
        let y = Self::sliders_top() + index as f32 * (SLIDER_HEIGHT_PX + SLIDER_GAP_PX) + 14.0;
        (margin, y, PANEL_WIDTH_PX - 2.0 * margin, SLIDER_HEIGHT_PX)
    }

    pub(crate) fn gravity_paint_area_top() -> f32 {
        Self::sliders_top() + 3.0 * (SLIDER_HEIGHT_PX + SLIDER_GAP_PX) + 14.0 + 14.0
    }

    /// Mały kwadrat checkboxa "GRAVITY" (Faza 1 TODO obiektów
    /// grawitacyjnych) — zaznaczony/klikalny, etykieta rysowana osobno po
    /// prawej w `build_ui_vertices`.
    pub(crate) fn gravity_checkbox_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        (margin, Self::gravity_paint_area_top(), 16.0, 16.0)
    }

    /// Przycisk zatwierdzenia bufora rysowania w `FallingBody` (klawisz
    /// ENTER robi to samo) — widoczny tylko gdy tryb gravity jest włączony.
    pub(crate) fn gravity_confirm_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        let y = Self::gravity_paint_area_top() + 24.0;
        (margin, y, PANEL_WIDTH_PX - 2.0 * margin, 22.0)
    }

    /// Checkbox "SPIN" (Faza 2 TODO) — modyfikator: gdy zaznaczony razem z
    /// GRAVITY, zatwierdzenie tworzy obracającą się `RotatingBody` zamiast
    /// tylko-translacyjnej `FallingBody`. Widoczny tylko gdy GRAVITY jest
    /// włączony (bez sensu samodzielnie).
    pub(crate) fn spin_checkbox_rect() -> (f32, f32, f32, f32) {
        let margin = 6.0;
        let y = Self::gravity_confirm_rect().1 + 30.0;
        (margin, y, 16.0, 16.0)
    }
}

pub(crate) fn push_rect(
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
pub(crate) fn font_glyph(c: u8) -> [u8; 5] {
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
pub(crate) fn draw_text(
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
pub(crate) enum PanelClick {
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
pub(crate) fn handle_panel_click(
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

pub(crate) fn apply_slider_value(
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

pub(crate) fn to_rgba_f32(c: [u8; 4]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0]
}

/// Buduje całą geometrię panelu na nowo co klatkę — tanie (garstka
/// prostokątów), i eliminuje wszelkie ryzyko niespójności między tym, co
/// narysowane, a bieżącym stanem (wybrany pędzel, grawitacja, prędkość).
pub(crate) fn build_ui_vertices(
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
