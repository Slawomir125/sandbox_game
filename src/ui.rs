//! Interfejs: prymitywy rysowania (prostokąty, czcionka bitmapowa) i mały
//! zestaw widgetów w stylu "immediate mode".
//!
//! Ten sam kod układu panelu wykonuje się przy rysowaniu i przy obsłudze
//! kliknięcia (`UiInput`) — to, co narysowane, i to, w co trafia klik, nie
//! mogą się rozjechać, bo pochodzą z jednego przebiegu.

/// Szerokość lewego panelu [px okna].
pub(crate) const PANEL_WIDTH_PX: f32 = 184.0;
const MARGIN: f32 = 6.0;
const TEXT_SCALE: f32 = 1.4;
const ROW_H: f32 = 16.0;
const GAP: f32 = 3.0;

pub(crate) const COL_TEXT: [f32; 4] = [0.78, 0.82, 0.88, 1.0];
pub(crate) const COL_DIM: [f32; 4] = [0.55, 0.58, 0.62, 1.0];
pub(crate) const COL_HEAD: [f32; 4] = [1.0, 0.86, 0.45, 1.0];
pub(crate) const COL_WARN: [f32; 4] = [1.0, 0.55, 0.4, 1.0];
pub(crate) const COL_OK: [f32; 4] = [0.5, 0.95, 0.55, 1.0];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct UiVertex {
    pub(crate) position: [f32; 2],
    pub(crate) color: [f32; 4],
}

pub(crate) const MAX_UI_VERTICES: usize = 131_072;

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_rect(vertices: &mut Vec<UiVertex>, x: f32, y: f32, w: f32, h: f32, color: [f32; 4], window_w: f32, window_h: f32) {
    if vertices.len() + 6 > MAX_UI_VERTICES {
        return;
    }
    let to_ndc = |px: f32, py: f32| -> [f32; 2] { [(px / window_w) * 2.0 - 1.0, 1.0 - (py / window_h) * 2.0] };
    let tl = to_ndc(x, y);
    let tr = to_ndc(x + w, y);
    let bl = to_ndc(x, y + h);
    let br = to_ndc(x + w, y + h);
    for p in [tl, tr, bl, tr, br, bl] {
        vertices.push(UiVertex { position: p, color });
    }
}

/// Odcinek jako ciąg kwadratów (wystarczające dla nakładek więzów/wykresów).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_line(v: &mut Vec<UiVertex>, x0: f32, y0: f32, x1: f32, y1: f32, thick: f32, color: [f32; 4], ww: f32, wh: f32) {
    let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    let n = (len / (thick * 0.7)).ceil().max(1.0) as usize;
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        push_rect(v, x - thick / 2.0, y - thick / 2.0, thick, thick, color, ww, wh);
    }
}

/// Czcionka 4×5: wiersze od góry, bity 3..0 = kolumny 0..3.
pub(crate) fn font_glyph(c: u8) -> [u8; 5] {
    match c {
        b' ' => [0x0, 0x0, 0x0, 0x0, 0x0],
        b'.' => [0x0, 0x0, 0x0, 0x0, 0x4],
        b',' => [0x0, 0x0, 0x0, 0x4, 0x8],
        b':' => [0x0, 0x4, 0x0, 0x4, 0x0],
        b'+' => [0x0, 0x2, 0x7, 0x2, 0x0],
        b'-' => [0x0, 0x0, 0x7, 0x0, 0x0],
        b'=' => [0x0, 0x7, 0x0, 0x7, 0x0],
        b'/' => [0x1, 0x2, 0x2, 0x4, 0x8],
        b'*' => [0x0, 0xA, 0x4, 0xA, 0x0],
        b'%' => [0x9, 0x2, 0x4, 0x9, 0x0],
        b'<' => [0x1, 0x2, 0x4, 0x2, 0x1],
        b'>' => [0x8, 0x4, 0x2, 0x4, 0x8],
        b'(' => [0x2, 0x4, 0x4, 0x4, 0x2],
        b')' => [0x4, 0x2, 0x2, 0x2, 0x4],
        b'[' => [0x6, 0x4, 0x4, 0x4, 0x6],
        b']' => [0x6, 0x2, 0x2, 0x2, 0x6],
        b'!' => [0x4, 0x4, 0x4, 0x0, 0x4],
        b'?' => [0x6, 0x1, 0x2, 0x0, 0x2],
        b'#' => [0xA, 0xF, 0xA, 0xF, 0xA],
        b'_' => [0x0, 0x0, 0x0, 0x0, 0xF],
        b'~' => [0x0, 0x5, 0xA, 0x0, 0x0],
        b'\'' => [0x4, 0x4, 0x0, 0x0, 0x0],
        b'"' => [0xA, 0xA, 0x0, 0x0, 0x0],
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
        _ => [0x5, 0xA, 0x5, 0xA, 0x5],
    }
}

/// Tekst (małe litery zamieniane na wielkie; polskie znaki → szachownica).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text(v: &mut Vec<UiVertex>, text: &str, x0: f32, y0: f32, scale: f32, color: [f32; 4], window_w: f32, window_h: f32) {
    let mut cx = x0;
    for c in text.bytes() {
        let glyph = font_glyph(c.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..4u8 {
                if bits & (0x8 >> col) != 0 {
                    push_rect(v, cx + col as f32 * scale, y0 + row as f32 * scale, scale, scale, color, window_w, window_h);
                }
            }
        }
        cx += 5.0 * scale;
    }
}

pub(crate) fn text_width(text: &str, scale: f32) -> f32 {
    text.len() as f32 * 5.0 * scale
}

pub(crate) fn to_rgba_f32(c: [u8; 4]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0]
}

/// Trafienie w wiersz listy.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum RowHit {
    Select,
    Delete,
}

/// Zdarzenie wejściowe przekazywane do przebiegu układu panelu.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum UiInput {
    None,
    /// Naciśnięcie LPM w punkcie.
    Press(f32, f32),
    /// Przeciąganie suwaka o danym id do pozycji x.
    Drag(f32, u32),
}

/// Stan edycji pola tekstowego, trwały między klatkami (należy do gry).
#[derive(Default)]
pub(crate) struct UiState {
    /// Edytowane pole: (id widgetu, bufor).
    pub(crate) edit: Option<(u32, String)>,
    /// Zatwierdzona wartość (Enter) czekająca na swój widget.
    pub(crate) commit: Option<(u32, String)>,
}

impl UiState {
    /// Klawisz dla edytowanego pola. Zwraca true, gdy zdarzenie zostało zużyte.
    pub(crate) fn key(&mut self, code: winit::keyboard::KeyCode, text: Option<&str>) -> bool {
        use winit::keyboard::KeyCode as K;
        let Some((id, buf)) = self.edit.as_mut() else { return false };
        match code {
            K::Enter | K::NumpadEnter => {
                self.commit = Some((*id, std::mem::take(buf)));
                self.edit = None;
            }
            K::Escape => self.edit = None,
            K::Backspace => {
                buf.pop();
            }
            _ => {
                if let Some(t) = text {
                    for c in t.chars() {
                        if (c.is_ascii_alphanumeric() || "._-+ ,:<>#[]".contains(c)) && buf.len() < 200 {
                            buf.push(c);
                        }
                    }
                }
            }
        }
        true
    }
}

pub(crate) struct ImUi<'a> {
    pub(crate) v: &'a mut Vec<UiVertex>,
    pub(crate) input: UiInput,
    pub(crate) y: f32,
    pub(crate) ww: f32,
    pub(crate) wh: f32,
    /// Obszar widgetów: lewa krawędź i szerokość (panel albo okno menu).
    x0: f32,
    wdt: f32,
    next_id: u32,
    /// Klik trafił w jakiś widget.
    pub(crate) consumed: bool,
    /// Suwak chwycony tym klikiem (do dalszego przeciągania).
    pub(crate) grabbed_slider: Option<u32>,
    state: &'a mut UiState,
}

impl<'a> ImUi<'a> {
    pub(crate) fn new(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32) -> Self {
        push_rect(v, 0.0, 0.0, PANEL_WIDTH_PX, wh, [0.08, 0.09, 0.11, 1.0], ww, wh);
        Self { v, input, y: MARGIN, ww, wh, x0: 0.0, wdt: PANEL_WIDTH_PX, next_id: 0, consumed: false, grabbed_slider: None, state }
    }

    /// Okno (menu) w zadanym prostokącie; id widgetów od 10000, żeby nie
    /// kolidowały z panelem.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32, x: f32, y: f32, w: f32, h: f32) -> Self {
        push_rect(v, 0.0, 0.0, ww, wh, [0.0, 0.0, 0.0, 0.55], ww, wh);
        push_rect(v, x - 2.0, y - 2.0, w + 4.0, h + 4.0, [0.35, 0.40, 0.48, 1.0], ww, wh);
        push_rect(v, x, y, w, h, [0.07, 0.08, 0.10, 1.0], ww, wh);
        // Klik poza oknem nie może trafić w panel ani świat pod spodem.
        let consumed_outside = matches!(input, UiInput::Press(px, py) if !(px >= x && px < x + w && py >= y && py < y + h));
        Self {
            v,
            input,
            y: y + MARGIN,
            ww,
            wh,
            x0: x,
            wdt: w,
            next_id: 10_000,
            consumed: consumed_outside,
            grabbed_slider: None,
            state,
        }
    }

    /// Okienko pływające (podgląd): bez przyciemnienia i bez przechwytywania
    /// kliknięć poza nim; tło rysuje wołający.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn floating(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32, x: f32, y: f32, w: f32, id_base: u32) -> Self {
        Self { v, input, y: y + 3.0, ww, wh, x0: x, wdt: w, next_id: id_base, consumed: false, grabbed_slider: None, state }
    }

    /// Wykres przebiegu (ostatnie próbki) z etykietą i zakresem.
    pub(crate) fn graph(&mut self, label: &str, values: &[f32]) {
        draw_text(self.v, label, self.left(), self.y, 1.1, COL_DIM, self.ww, self.wh);
        self.y += 8.0;
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), 40.0);
        self.y += h + 4.0;
        push_rect(self.v, x, y, w, h, [0.11, 0.12, 0.15, 1.0], self.ww, self.wh);
        if values.len() < 2 {
            return;
        }
        let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(lo + 1e-6);
        let n = values.len() as f32;
        let mut prev: Option<(f32, f32)> = None;
        for (k, &val) in values.iter().enumerate() {
            let px = x + k as f32 / (n - 1.0) * w;
            let py = y + h - 2.0 - (val - lo) / (hi - lo) * (h - 4.0);
            if let Some((qx, qy)) = prev {
                push_line(self.v, qx, qy, px, py, 1.4, [1.0, 0.8, 0.3, 1.0], self.ww, self.wh);
            }
            prev = Some((px, py));
        }
        let fmt = |v: f32| if v.abs() >= 100.0 { format!("{v:.0}") } else { format!("{v:.2}") };
        draw_text(self.v, &fmt(hi), x + w - 40.0, y + 2.0, 1.1, COL_DIM, self.ww, self.wh);
        draw_text(self.v, &fmt(lo), x + w - 40.0, y + h - 8.0, 1.1, COL_DIM, self.ww, self.wh);
        draw_text(self.v, &fmt(*values.last().unwrap()), x + 3.0, y + 2.0, 1.2, [1.0, 0.85, 0.4, 1.0], self.ww, self.wh);
    }

    fn left(&self) -> f32 {
        self.x0 + MARGIN
    }

    fn inner_w(&self) -> f32 {
        self.wdt - 2.0 * MARGIN
    }

    /// Duży nagłówek (tytuł okna).
    pub(crate) fn title(&mut self, text: &str) {
        let scale = 2.4;
        let tw = text_width(text, scale);
        draw_text(self.v, text, self.x0 + (self.wdt - tw) / 2.0, self.y + 2.0, scale, COL_HEAD, self.ww, self.wh);
        self.y += 5.0 * scale + 12.0;
    }

    /// Pole tekstowe: klik → edycja, Enter → zwraca zatwierdzony tekst.
    pub(crate) fn text_field(&mut self, label: &str, value: &str) -> Option<String> {
        self.text_field_focus(label, value, false)
    }

    /// Jak `text_field`; `focus` — od razu edycja z tekstem `value`
    /// (np. wybrana linia programu). Długi tekst pokazuje swój koniec.
    pub(crate) fn text_field_focus(&mut self, label: &str, value: &str, focus: bool) -> Option<String> {
        let id = self.next_id;
        if focus {
            self.state.edit = Some((id, value.to_string()));
        }
        self.next_id += 1;
        draw_text(self.v, label, self.left(), self.y, 1.2, COL_DIM, self.ww, self.wh);
        self.y += 9.0;
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), ROW_H);
        self.y += h + GAP;
        let editing = self.state.edit.as_ref().is_some_and(|(e, _)| *e == id);
        push_rect(self.v, x, y, w, h, if editing { [0.15, 0.20, 0.30, 1.0] } else { [0.13, 0.14, 0.16, 1.0] }, self.ww, self.wh);
        let shown = if editing { format!("{}_", self.state.edit.as_ref().unwrap().1) } else { value.to_string() };
        let fit = ((w - 8.0) / (5.0 * TEXT_SCALE)).max(1.0) as usize;
        let n = shown.chars().count();
        let shown: String = shown.chars().skip(n.saturating_sub(fit)).collect();
        draw_text(self.v, &shown, x + 4.0, y + 4.5, TEXT_SCALE, COL_TEXT, self.ww, self.wh);
        if self.pressed_in(x, y, w, h) {
            self.state.edit = Some((id, value.to_string()));
        }
        if self.state.commit.as_ref().is_some_and(|(c, _)| *c == id) {
            return self.state.commit.take().map(|(_, t)| t);
        }
        None
    }
    fn pressed_in(&mut self, x: f32, y: f32, w: f32, h: f32) -> bool {
        if let UiInput::Press(px, py) = self.input {
            if !self.consumed && px >= x && px < x + w && py >= y && py < y + h {
                self.consumed = true;
                return true;
            }
        }
        false
    }

    pub(crate) fn space(&mut self, h: f32) {
        self.y += h;
    }

    pub(crate) fn heading(&mut self, text: &str) {
        self.y += 2.0;
        draw_text(self.v, text, self.left(), self.y, TEXT_SCALE, COL_HEAD, self.ww, self.wh);
        self.y += 5.0 * TEXT_SCALE + 5.0;
    }

    pub(crate) fn text(&mut self, text: &str, color: [f32; 4]) {
        // Proste zawijanie po słowach do szerokości panelu.
        let scale = 1.2;
        let max_chars = (self.inner_w() / (5.0 * scale)) as usize;
        let mut line = String::new();
        let mut lines = Vec::new();
        for word in text.split(' ') {
            if !line.is_empty() && line.len() + 1 + word.len() > max_chars {
                lines.push(std::mem::take(&mut line));
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            lines.push(line);
        }
        for l in lines {
            draw_text(self.v, &l, self.left(), self.y, scale, color, self.ww, self.wh);
            self.y += 5.0 * scale + 3.0;
        }
    }

    pub(crate) fn button(&mut self, label: &str, highlighted: bool) -> bool {
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), ROW_H);
        self.y += h + GAP;
        self.draw_button(x, y, w, h, label, highlighted);
        self.pressed_in(x, y, w, h)
    }

    fn draw_button(&mut self, x: f32, y: f32, w: f32, h: f32, label: &str, highlighted: bool) {
        let bg = if highlighted { [0.30, 0.46, 0.70, 1.0] } else { [0.17, 0.18, 0.21, 1.0] };
        push_rect(self.v, x, y, w, h, bg, self.ww, self.wh);
        let scale = if text_width(label, TEXT_SCALE) + 4.0 <= w { TEXT_SCALE } else { 1.0 };
        let tw = text_width(label, scale);
        let col = if highlighted { [1.0, 1.0, 1.0, 1.0] } else { COL_TEXT };
        draw_text(self.v, label, x + (w - tw) / 2.0 + scale * 0.5, y + (h - 5.0 * scale) / 2.0, scale, col, self.ww, self.wh);
    }

    /// Rząd przycisków (zawijany po `per_row`); zwraca indeks klikniętego.
    pub(crate) fn choice(&mut self, labels: &[&str], selected: Option<usize>, per_row: usize) -> Option<usize> {
        let mut hit = None;
        let per_row = per_row.max(1);
        for (row_i, row) in labels.chunks(per_row).enumerate() {
            let n = per_row as f32;
            let bw = (self.inner_w() - GAP * (n - 1.0)) / n;
            let y = self.y;
            for (k, label) in row.iter().enumerate() {
                let idx = row_i * per_row + k;
                let x = self.left() + k as f32 * (bw + GAP);
                self.draw_button(x, y, bw, ROW_H, label, selected == Some(idx));
                if self.pressed_in(x, y, bw, ROW_H) {
                    hit = Some(idx);
                }
            }
            self.y += ROW_H + GAP;
        }
        hit
    }

    pub(crate) fn checkbox(&mut self, label: &str, value: &mut bool) -> bool {
        let (x, y) = (self.left(), self.y);
        push_rect(self.v, x, y + 1.0, 12.0, 12.0, [0.18, 0.18, 0.20, 1.0], self.ww, self.wh);
        if *value {
            push_rect(self.v, x + 3.0, y + 4.0, 6.0, 6.0, [0.35, 0.9, 0.45, 1.0], self.ww, self.wh);
        }
        draw_text(self.v, label, x + 18.0, y + 3.0, TEXT_SCALE, COL_TEXT, self.ww, self.wh);
        self.y += ROW_H;
        if self.pressed_in(x, y, self.inner_w(), ROW_H) {
            *value = !*value;
            return true;
        }
        false
    }

    /// Suwak z etykietą i wartością. `log`: skala logarytmiczna (min > 0).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn slider(&mut self, label: &str, value: &mut f32, min: f32, max: f32, log: bool, value_text: &str) -> bool {
        let id = self.next_id;
        self.next_id += 1;
        draw_text(self.v, label, self.left(), self.y, 1.2, COL_DIM, self.ww, self.wh);
        // Wartość klikalna: wpisanie dokładnej liczby (Enter zatwierdza).
        let editing = self.state.edit.as_ref().is_some_and(|(e, _)| *e == id);
        let shown = if editing { format!("{}_", self.state.edit.as_ref().unwrap().1) } else { value_text.to_string() };
        let tw = text_width(&shown, 1.2);
        let vx = self.x0 + self.wdt - MARGIN - tw;
        if editing {
            push_rect(self.v, vx - 2.0, self.y - 2.0, tw + 4.0, 10.0, [0.15, 0.20, 0.30, 1.0], self.ww, self.wh);
        } else {
            push_rect(self.v, vx - 2.0, self.y + 7.0, tw + 4.0, 1.0, [0.3, 0.35, 0.42, 1.0], self.ww, self.wh);
        }
        draw_text(self.v, &shown, vx, self.y, 1.2, COL_TEXT, self.ww, self.wh);
        let value_hit = self.pressed_in(vx - 4.0, self.y - 3.0, tw + 8.0, 12.0);
        if value_hit {
            let num: String = value_text.chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
            self.state.edit = Some((id, num));
        }
        let mut committed = false;
        if self.state.commit.as_ref().is_some_and(|(c, _)| *c == id) {
            if let Some((_, t)) = self.state.commit.take() {
                if let Ok(v) = t.trim().parse::<f32>() {
                    *value = v.clamp(min.min(max), max.max(min));
                    committed = true;
                }
            }
        }
        self.y += 9.0;
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), 8.0);
        self.y += h + 6.0;
        let to_t = |v: f32| if log { ((v.max(min) / min).ln() / (max / min).ln()).clamp(0.0, 1.0) } else { ((v - min) / (max - min)).clamp(0.0, 1.0) };
        let from_t = |t: f32| if log { min * (max / min).powf(t) } else { min + t * (max - min) };
        push_rect(self.v, x, y, w, h, [0.18, 0.18, 0.20, 1.0], self.ww, self.wh);
        let t = to_t(*value);
        push_rect(self.v, x, y, w * t, h, [0.3, 0.6, 0.9, 1.0], self.ww, self.wh);
        let mut changed = committed;
        if self.pressed_in(x, y - 3.0, w, h + 6.0) {
            if let UiInput::Press(px, _) = self.input {
                *value = from_t(((px - x) / w).clamp(0.0, 1.0));
                self.grabbed_slider = Some(id);
                changed = true;
            }
        }
        if let UiInput::Drag(px, did) = self.input {
            if did == id {
                *value = from_t(((px - x) / w).clamp(0.0, 1.0));
                changed = true;
            }
        }
        changed
    }

    /// Siatka kafelków z kolorem i etykietą (2 kolumny).
    pub(crate) fn swatches(&mut self, items: &[([u8; 4], &str)], selected: Option<usize>) -> Option<usize> {
        let cols = 2;
        let cw = (self.inner_w() - GAP) / cols as f32;
        let mut hit = None;
        for (k, (color, label)) in items.iter().enumerate() {
            let (col, row) = (k % cols, k / cols);
            let x = self.left() + col as f32 * (cw + GAP);
            let y = self.y + row as f32 * (ROW_H + 2.0);
            if selected == Some(k) {
                push_rect(self.v, x - 1.0, y - 1.0, cw + 2.0, ROW_H + 2.0, [1.0, 0.9, 0.2, 1.0], self.ww, self.wh);
            }
            push_rect(self.v, x, y, cw, ROW_H, [0.13, 0.14, 0.16, 1.0], self.ww, self.wh);
            push_rect(self.v, x + 2.0, y + 2.0, ROW_H - 4.0, ROW_H - 4.0, to_rgba_f32(*color), self.ww, self.wh);
            draw_text(self.v, label, x + ROW_H + 2.0, y + 5.0, 1.2, COL_TEXT, self.ww, self.wh);
            if self.pressed_in(x, y, cw, ROW_H) {
                hit = Some(k);
            }
        }
        let rows = items.len().div_ceil(cols);
        self.y += rows as f32 * (ROW_H + 2.0) + GAP;
        hit
    }

    /// Wiersz listy: kropka stanu, tekst (klik = wybór), przycisk "X".
    pub(crate) fn list_row(&mut self, text: &str, dot: Option<[f32; 4]>, color: [f32; 4], selected: bool) -> Option<RowHit> {
        let (x, y) = (self.left(), self.y);
        if selected {
            push_rect(self.v, x - 2.0, y - 1.0, self.inner_w() + 4.0, 13.0, [0.22, 0.30, 0.45, 1.0], self.ww, self.wh);
        }
        let mut tx = x;
        if let Some(c) = dot {
            push_rect(self.v, x, y + 3.0, 6.0, 6.0, c, self.ww, self.wh);
            tx += 9.0;
        }
        let xw = 12.0;
        let max_chars = ((self.inner_w() - (tx - x) - xw - 4.0) / 6.0) as usize;
        let shown: String = text.chars().take(max_chars).collect();
        draw_text(self.v, &shown, tx, y + 2.0, 1.2, color, self.ww, self.wh);
        let bx = self.x0 + self.wdt - MARGIN - xw;
        push_rect(self.v, bx, y, xw, 11.0, [0.45, 0.16, 0.16, 1.0], self.ww, self.wh);
        draw_text(self.v, "X", bx + 3.5, y + 2.5, 1.2, [1.0, 0.9, 0.9, 1.0], self.ww, self.wh);
        self.y += 13.0;
        if self.pressed_in(bx, y, xw, 11.0) {
            Some(RowHit::Delete)
        } else if self.pressed_in(x, y, bx - x - 2.0, 12.0) {
            Some(RowHit::Select)
        } else {
            None
        }
    }
}
