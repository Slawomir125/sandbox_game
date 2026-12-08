//! Interface: drawing primitives (rectangles, 5×7 bitmap font) and a small set
//! of "immediate mode" widgets.
//!
//! The same panel layout code runs when drawing and when handling a click
//! (`UiInput`): what is drawn and what a click hits cannot drift apart, because
//! they come from one pass.
//!
//! All UI coordinates are in LOGICAL pixels (physical pixel × UI scale). The
//! scale arrives via `set_ui_scale`; text snaps to whole physical pixels so the
//! glyphs stay sharp at any scale.

mod font;

use std::cell::Cell;

pub(crate) use font::glyph;
use font::{ADVANCE, CAP_H, GLYPH_ROWS, GLYPH_W};

/// Width of the left panel [logical px].
pub(crate) const PANEL_WIDTH_PX: f32 = 240.0;
const MARGIN: f32 = 8.0;
/// Height of a widget row (button, field) [logical px].
pub(crate) const ROW_H: f32 = 20.0;
const GAP: f32 = 4.0;

/// Normal text size [logical px per glyph point, before snapping].
pub(crate) const TXT: f32 = 1.0;
/// Window title size.
pub(crate) const TXT_TITLE: f32 = 2.0;

/// Paleta interfejsu — jedno miejsce na wszystkie kolory.
pub(crate) mod theme {
    pub(crate) const BG_PANEL: [f32; 4] = [0.085, 0.094, 0.115, 1.0];
    pub(crate) const BG_WINDOW: [f32; 4] = [0.075, 0.083, 0.102, 0.97];
    pub(crate) const BG_TITLE: [f32; 4] = [0.15, 0.22, 0.34, 1.0];
    pub(crate) const BG_WIDGET: [f32; 4] = [0.155, 0.168, 0.200, 1.0];
    pub(crate) const BG_HOVER: [f32; 4] = [0.215, 0.235, 0.280, 1.0];
    pub(crate) const BG_FIELD: [f32; 4] = [0.115, 0.125, 0.150, 1.0];
    pub(crate) const BG_GRAPH: [f32; 4] = [0.105, 0.115, 0.140, 1.0];
    pub(crate) const BG_SELECTED: [f32; 4] = [0.18, 0.27, 0.42, 1.0];
    pub(crate) const BORDER: [f32; 4] = [0.255, 0.275, 0.325, 1.0];
    pub(crate) const BORDER_WINDOW: [f32; 4] = [0.33, 0.38, 0.46, 1.0];
    pub(crate) const HIGHLIGHT: [f32; 4] = [1.0, 1.0, 1.0, 0.05];
    pub(crate) const ACCENT: [f32; 4] = [0.24, 0.47, 0.80, 1.0];
    pub(crate) const ACCENT_HOVER: [f32; 4] = [0.31, 0.55, 0.88, 1.0];
    pub(crate) const ACCENT_BORDER: [f32; 4] = [0.45, 0.66, 0.95, 1.0];
    pub(crate) const DANGER: [f32; 4] = [0.42, 0.16, 0.17, 1.0];
    pub(crate) const DANGER_HOVER: [f32; 4] = [0.66, 0.22, 0.22, 1.0];
    pub(crate) const TRACK: [f32; 4] = [0.20, 0.215, 0.255, 1.0];
    pub(crate) const PLOT: [f32; 4] = [1.0, 0.78, 0.30, 1.0];
    pub(crate) const BACKDROP: [f32; 4] = [0.0, 0.0, 0.0, 0.6];
    pub(crate) const HUD_BG: [f32; 4] = [0.04, 0.045, 0.06, 0.78];

    pub(crate) const TEXT: [f32; 4] = [0.87, 0.89, 0.93, 1.0];
    pub(crate) const TEXT_DIM: [f32; 4] = [0.56, 0.60, 0.67, 1.0];
    pub(crate) const TEXT_BRIGHT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    pub(crate) const HEAD: [f32; 4] = [1.0, 0.80, 0.42, 1.0];
    pub(crate) const WARN: [f32; 4] = [1.0, 0.52, 0.42, 1.0];
    pub(crate) const OK: [f32; 4] = [0.48, 0.90, 0.56, 1.0];

    pub(crate) const DOT_OFF: [f32; 4] = [0.62, 0.18, 0.18, 1.0];
    pub(crate) const DOT_ACTIVE: [f32; 4] = [0.32, 1.0, 0.42, 1.0];
    pub(crate) const DOT_IDLE: [f32; 4] = [0.32, 0.33, 0.37, 1.0];
}

pub(crate) const COL_TEXT: [f32; 4] = theme::TEXT;
pub(crate) const COL_DIM: [f32; 4] = theme::TEXT_DIM;
pub(crate) const COL_HEAD: [f32; 4] = theme::HEAD;
pub(crate) const COL_WARN: [f32; 4] = theme::WARN;
pub(crate) const COL_OK: [f32; 4] = theme::OK;

// ── Skala i przycinanie ──────────────────────────────────────────────────

thread_local! {
    static UI_SCALE: Cell<f32> = const { Cell::new(1.0) };
    /// Clip rectangle (x0, y0, x1, y1) [logical px].
    static CLIP: Cell<[f32; 4]> = const { Cell::new([f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY]) };
}

/// Skala UI: piksele fizyczne na piksel logiczny.
pub(crate) fn set_ui_scale(s: f32) {
    UI_SCALE.with(|c| c.set(s.max(0.25)));
}

pub(crate) fn ui_scale() -> f32 {
    UI_SCALE.with(|c| c.get())
}

/// Value snapped to a whole physical pixel.
pub(crate) fn snap(v: f32) -> f32 {
    let s = ui_scale();
    (v * s).round() / s
}

fn set_clip(r: [f32; 4]) {
    CLIP.with(|c| c.set(r));
}

fn clear_clip() {
    set_clip([f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY]);
}

// ── Prymitywy ────────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct UiVertex {
    pub(crate) position: [f32; 2],
    pub(crate) color: [f32; 4],
}

pub(crate) const MAX_UI_VERTICES: usize = 262_144;

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_rect(vertices: &mut Vec<UiVertex>, x: f32, y: f32, w: f32, h: f32, color: [f32; 4], window_w: f32, window_h: f32) {
    if vertices.len() + 6 > MAX_UI_VERTICES {
        return;
    }
    let [cx0, cy0, cx1, cy1] = CLIP.with(|c| c.get());
    let (x0, y0, x1, y1) = (x.max(cx0), y.max(cy0), (x + w).min(cx1), (y + h).min(cy1));
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let to_ndc = |px: f32, py: f32| -> [f32; 2] { [(px / window_w) * 2.0 - 1.0, 1.0 - (py / window_h) * 2.0] };
    let tl = to_ndc(x0, y0);
    let tr = to_ndc(x1, y0);
    let bl = to_ndc(x0, y1);
    let br = to_ndc(x1, y1);
    for p in [tl, tr, bl, tr, br, bl] {
        vertices.push(UiVertex { position: p, color });
    }
}

/// Rectangle with a 1 px (physical) border and a background.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_frame(v: &mut Vec<UiVertex>, x: f32, y: f32, w: f32, h: f32, bg: [f32; 4], border: [f32; 4], ww: f32, wh: f32) {
    let b = 1.0 / ui_scale();
    push_rect(v, x, y, w, h, border, ww, wh);
    push_rect(v, x + b, y + b, w - 2.0 * b, h - 2.0 * b, bg, ww, wh);
}

/// Line segment as a series of squares (enough for constraint/chart overlays).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_line(v: &mut Vec<UiVertex>, x0: f32, y0: f32, x1: f32, y1: f32, thick: f32, color: [f32; 4], ww: f32, wh: f32) {
    let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    // Horizontal/vertical segment: one rectangle.
    if (y1 - y0).abs() < 1e-3 || (x1 - x0).abs() < 1e-3 {
        let (lx, ly) = (x0.min(x1), y0.min(y1));
        push_rect(v, lx - thick / 2.0, ly - thick / 2.0, (x1 - x0).abs() + thick, (y1 - y0).abs() + thick, color, ww, wh);
        return;
    }
    let n = (len / (thick * 0.7)).ceil().max(1.0) as usize;
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        push_rect(v, x - thick / 2.0, y - thick / 2.0, thick, thick, color, ww, wh);
    }
}

/// Glyph point size [logical px] after snapping to physical pixels.
pub(crate) fn glyph_px(size: f32) -> f32 {
    let s = ui_scale();
    (size * s).round().max(1.0) / s
}

/// Capital letter height [logical px].
pub(crate) fn cap_height(size: f32) -> f32 {
    CAP_H as f32 * glyph_px(size)
}

/// Spacing between text lines [logical px] (with descenders).
pub(crate) fn line_height(size: f32) -> f32 {
    (CAP_H + 4) as f32 * glyph_px(size)
}

/// Width of one character with spacing [logical px].
pub(crate) fn char_width(size: f32) -> f32 {
    ADVANCE as f32 * glyph_px(size)
}

pub(crate) fn text_width(text: &str, size: f32) -> f32 {
    let n = text.chars().count();
    if n == 0 {
        0.0
    } else {
        n as f32 * char_width(size) - glyph_px(size)
    }
}

/// How many characters fit in width `w`.
pub(crate) fn chars_fitting(w: f32, size: f32) -> usize {
    ((w + glyph_px(size)) / char_width(size)).max(0.0) as usize
}

/// Text shortened to width `w` (with an ellipsis).
pub(crate) fn ellipsize(text: &str, w: f32, size: f32) -> String {
    let fit = chars_fitting(w, size);
    let n = text.chars().count();
    if n <= fit {
        text.to_string()
    } else if fit == 0 {
        String::new()
    } else {
        let mut s: String = text.chars().take(fit - 1).collect();
        s.push('…');
        s
    }
}

/// Text: (x, y) = top-left corner of a capital letter. Each horizontal run of
/// lit glyph points is one rectangle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text(v: &mut Vec<UiVertex>, text: &str, x0: f32, y0: f32, size: f32, color: [f32; 4], window_w: f32, window_h: f32) {
    draw_text_ex(v, text, x0, y0, size, color, false, window_w, window_h);
}

/// Bold: each run widened by one point to the right.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text_bold(v: &mut Vec<UiVertex>, text: &str, x0: f32, y0: f32, size: f32, color: [f32; 4], window_w: f32, window_h: f32) {
    draw_text_ex(v, text, x0, y0, size, color, true, window_w, window_h);
}

#[allow(clippy::too_many_arguments)]
fn draw_text_ex(v: &mut Vec<UiVertex>, text: &str, x0: f32, y0: f32, size: f32, color: [f32; 4], bold: bool, ww: f32, wh: f32) {
    let p = glyph_px(size);
    // Bold by 1 physical pixel (for small text: by a whole point).
    let bold_w = if p * ui_scale() >= 2.0 { 1.0 / ui_scale() } else { p };
    let (x0, y0) = (snap(x0), snap(y0));
    let mut cx = x0;
    for c in text.chars() {
        let gl = glyph(c);
        for (row, &bits) in gl.iter().enumerate().take(GLYPH_ROWS) {
            let mut col = 0;
            while col < GLYPH_W {
                if bits & (0x10 >> col) == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < GLYPH_W && bits & (0x10 >> col) != 0 {
                    col += 1;
                }
                let extra = if bold { bold_w } else { 0.0 };
                push_rect(v, cx + start as f32 * p, y0 + row as f32 * p, (col - start) as f32 * p + extra, p, color, ww, wh);
            }
        }
        cx += ADVANCE as f32 * p;
    }
}

pub(crate) fn to_rgba_f32(c: [u8; 4]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0]
}

/// Window frame with a title bar and (optionally) a close button.
/// Returns the close button rectangle (x, y, w, h).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_window_frame(
    v: &mut Vec<UiVertex>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: Option<&str>,
    close_hovered: bool,
    ww: f32,
    wh: f32,
) -> (f32, f32, f32, f32) {
    // Shadow.
    push_rect(v, x + 3.0, y + 4.0, w, h, [0.0, 0.0, 0.0, 0.35], ww, wh);
    push_frame(v, x, y, w, h, theme::BG_WINDOW, theme::BORDER_WINDOW, ww, wh);
    let th = WINDOW_TITLE_H;
    let close = (x + w - th, y, th, th);
    if let Some(t) = title {
        let b = 1.0 / ui_scale();
        push_rect(v, x + b, y + b, w - 2.0 * b, th - b, theme::BG_TITLE, ww, wh);
        let shown = ellipsize(t, w - th - 12.0, TXT);
        draw_text_bold(v, &shown, x + 6.0, y + (th - cap_height(TXT)) / 2.0, TXT, theme::TEXT_BRIGHT, ww, wh);
        push_rect(v, close.0, close.1 + b, close.2 - b, close.3 - b, if close_hovered { theme::DANGER_HOVER } else { theme::DANGER }, ww, wh);
        let cw = text_width("×", TXT);
        draw_text(v, "×", close.0 + (th - cw) / 2.0, y + (th - cap_height(TXT)) / 2.0, TXT, theme::TEXT_BRIGHT, ww, wh);
    }
    close
}

/// Title bar height of floating windows [logical px].
pub(crate) const WINDOW_TITLE_H: f32 = 18.0;

/// Trafienie w wiersz listy.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum RowHit {
    Select,
    Delete,
}

/// Input event passed to the panel layout pass.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum UiInput {
    None,
    /// Left mouse press at a point.
    Press(f32, f32),
    /// Dragging the slider with the given id to position x.
    Drag(f32, u32),
}

/// Text field edit state, persistent between frames (owned by the game).
#[derive(Default)]
pub(crate) struct UiState {
    /// Edytowane pole: (id widgetu, bufor).
    pub(crate) edit: Option<(u32, String)>,
    /// Committed value (Enter) waiting for its widget.
    pub(crate) commit: Option<(u32, String)>,
    /// Cursor [logical px], for widget highlighting; None = none.
    pub(crate) cursor: Option<(f32, f32)>,
    /// The cursor points at a clickable widget (set while drawing the frame).
    pub(crate) hot: bool,
}

impl UiState {
    /// Key for the edited field. Returns true when the event was consumed.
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
                        let polish = "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ".contains(c);
                        if (c.is_ascii_alphanumeric() || polish || "._-+ ,:<>#[]".contains(c)) && buf.chars().count() < 200 {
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
    /// Widget area: left edge and width (panel or menu window).
    x0: f32,
    wdt: f32,
    next_id: u32,
    /// The click hit some widget.
    pub(crate) consumed: bool,
    /// Slider grabbed by this click (for further dragging).
    pub(crate) grabbed_slider: Option<u32>,
    /// Vertical range in which widgets accept clicks (scrolled content).
    clip_y: (f32, f32),
    /// Scrolling: top edge of the area and the current offset.
    scroll: Option<(f32, f32)>,
    state: &'a mut UiState,
}

impl<'a> ImUi<'a> {
    pub(crate) fn new(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32) -> Self {
        clear_clip();
        push_rect(v, 0.0, 0.0, PANEL_WIDTH_PX, wh, theme::BG_PANEL, ww, wh);
        push_rect(v, PANEL_WIDTH_PX - 1.0 / ui_scale(), 0.0, 1.0 / ui_scale(), wh, theme::BORDER, ww, wh);
        Self {
            v,
            input,
            y: MARGIN,
            ww,
            wh,
            x0: 0.0,
            wdt: PANEL_WIDTH_PX,
            next_id: 0,
            consumed: false,
            grabbed_slider: None,
            clip_y: (f32::NEG_INFINITY, f32::INFINITY),
            scroll: None,
            state,
        }
    }

    /// Window (menu) in the given rectangle; widget ids from 10000 so they do not
    /// collide with the panel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32, x: f32, y: f32, w: f32, h: f32) -> Self {
        clear_clip();
        push_rect(v, 0.0, 0.0, ww, wh, theme::BACKDROP, ww, wh);
        draw_window_frame(v, x, y, w, h, None, false, ww, wh);
        // A click outside the window must not hit the panel or the world below.
        let consumed_outside = matches!(input, UiInput::Press(px, py) if !(px >= x && px < x + w && py >= y && py < y + h));
        Self {
            v,
            input,
            y: y + MARGIN + 4.0,
            ww,
            wh,
            x0: x + 6.0,
            wdt: w - 12.0,
            next_id: 10_000,
            consumed: consumed_outside,
            grabbed_slider: None,
            clip_y: (f32::NEG_INFINITY, f32::INFINITY),
            scroll: None,
            state,
        }
    }

    /// Floating window (preview): no dimming and no capturing of clicks outside it;
    /// the caller draws the background.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn floating(v: &'a mut Vec<UiVertex>, state: &'a mut UiState, input: UiInput, ww: f32, wh: f32, x: f32, y: f32, w: f32, id_base: u32) -> Self {
        clear_clip();
        Self {
            v,
            input,
            y: y + 5.0,
            ww,
            wh,
            x0: x,
            wdt: w,
            next_id: id_base,
            consumed: false,
            grabbed_slider: None,
            clip_y: (f32::NEG_INFINITY, f32::INFINITY),
            scroll: None,
            state,
        }
    }

    /// Start of scrolled content in the band `top..bottom`, shifted by `offset`
    /// [px]. Drawing and clicks outside the band are clipped.
    pub(crate) fn begin_scroll(&mut self, top: f32, bottom: f32, offset: f32) {
        self.clip_y = (top, bottom);
        set_clip([self.x0, top, self.x0 + self.wdt, bottom]);
        self.scroll = Some((top, offset));
        self.y = top + GAP - offset;
    }

    /// End of scrolled content: draws the scroll bar, returns the maximum offset
    /// (0: everything fits).
    pub(crate) fn end_scroll(&mut self) -> f32 {
        let Some((top, offset)) = self.scroll.take() else { return 0.0 };
        let bottom = self.clip_y.1;
        let content = self.y + offset - top + MARGIN;
        let view = bottom - top;
        let max = (content - view).max(0.0);
        clear_clip();
        self.clip_y = (f32::NEG_INFINITY, f32::INFINITY);
        if max > 0.0 {
            let x = self.x0 + self.wdt - 4.0;
            push_rect(self.v, x, top + 2.0, 3.0, view - 4.0, [1.0, 1.0, 1.0, 0.05], self.ww, self.wh);
            let th = (view * view / content).max(20.0);
            let ty = top + 2.0 + (view - 4.0 - th) * (offset / max).clamp(0.0, 1.0);
            push_rect(self.v, x, ty, 3.0, th, [1.0, 1.0, 1.0, 0.28], self.ww, self.wh);
        }
        max
    }

    fn in_clip(&self, py: f32) -> bool {
        py >= self.clip_y.0 && py < self.clip_y.1
    }

    /// Cursor over a rectangle (and over the visible part of the content).
    fn hovered(&mut self, x: f32, y: f32, w: f32, h: f32) -> bool {
        let Some((cx, cy)) = self.state.cursor else { return false };
        let hit = cx >= x && cx < x + w && cy >= y && cy < y + h && self.in_clip(cy);
        if hit {
            self.state.hot = true;
        }
        hit
    }

    fn pressed_in(&mut self, x: f32, y: f32, w: f32, h: f32) -> bool {
        if let UiInput::Press(px, py) = self.input {
            if !self.consumed && px >= x && px < x + w && py >= y && py < y + h && self.in_clip(py) {
                self.consumed = true;
                return true;
            }
        }
        false
    }

    pub(crate) fn left(&self) -> f32 {
        self.x0 + MARGIN
    }

    pub(crate) fn inner_w(&self) -> f32 {
        self.wdt - 2.0 * MARGIN
    }

    /// Trace chart (latest samples) with a label and range.
    pub(crate) fn graph(&mut self, label: &str, values: &[f32]) {
        draw_text(self.v, label, self.left(), self.y, TXT, COL_DIM, self.ww, self.wh);
        self.y += line_height(TXT);
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), 44.0);
        self.y += h + GAP;
        draw_graph(self.v, x, y, w, h, values, None, self.ww, self.wh);
    }

    /// Large heading (window title), centred.
    pub(crate) fn title(&mut self, text: &str) {
        let tw = text_width(text, TXT_TITLE);
        draw_text(self.v, text, self.x0 + (self.wdt - tw) / 2.0, self.y + 4.0, TXT_TITLE, COL_HEAD, self.ww, self.wh);
        self.y += cap_height(TXT_TITLE) + 16.0;
    }

    /// Pole tekstowe: klik → edycja, Enter → zwraca zatwierdzony tekst.
    pub(crate) fn text_field(&mut self, label: &str, value: &str) -> Option<String> {
        self.text_field_focus(label, value, false)
    }

    /// Like `text_field`; `focus`: start editing right away with text `value`
    /// (e.g. the selected program line). Long text shows its end.
    pub(crate) fn text_field_focus(&mut self, label: &str, value: &str, focus: bool) -> Option<String> {
        let id = self.next_id;
        if focus {
            self.state.edit = Some((id, value.to_string()));
        }
        self.next_id += 1;
        if !label.is_empty() {
            draw_text(self.v, label, self.left(), self.y, TXT, COL_DIM, self.ww, self.wh);
            self.y += line_height(TXT);
        }
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), ROW_H);
        self.y += h + GAP;
        let editing = self.state.edit.as_ref().is_some_and(|(e, _)| *e == id);
        let hov = self.hovered(x, y, w, h);
        let border = if editing { theme::ACCENT_BORDER } else if hov { theme::BORDER_WINDOW } else { theme::BORDER };
        push_frame(self.v, x, y, w, h, theme::BG_FIELD, border, self.ww, self.wh);
        let shown = if editing { format!("{}_", self.state.edit.as_ref().unwrap().1) } else { value.to_string() };
        let fit = chars_fitting(w - 10.0, TXT).max(1);
        let n = shown.chars().count();
        let shown: String = shown.chars().skip(n.saturating_sub(fit)).collect();
        draw_text(self.v, &shown, x + 5.0, y + (h - cap_height(TXT)) / 2.0, TXT, COL_TEXT, self.ww, self.wh);
        if self.pressed_in(x, y, w, h) {
            self.state.edit = Some((id, value.to_string()));
        }
        if self.state.commit.as_ref().is_some_and(|(c, _)| *c == id) {
            return self.state.commit.take().map(|(_, t)| t);
        }
        None
    }

    pub(crate) fn space(&mut self, h: f32) {
        self.y += h;
    }

    /// Section heading with a separator line.
    pub(crate) fn heading(&mut self, text: &str) {
        self.y += 6.0;
        draw_text_bold(self.v, text, self.left(), self.y, TXT, COL_HEAD, self.ww, self.wh);
        self.y += cap_height(TXT) + 4.0;
        push_rect(self.v, self.left(), self.y, self.inner_w(), 1.0 / ui_scale(), theme::BORDER, self.ww, self.wh);
        self.y += 6.0;
    }

    /// Paragraph word-wrapped to the area width.
    pub(crate) fn text(&mut self, text: &str, color: [f32; 4]) {
        let max_chars = chars_fitting(self.inner_w(), TXT).max(1);
        for l in wrap(text, max_chars) {
            draw_text(self.v, &l, self.left(), self.y, TXT, color, self.ww, self.wh);
            self.y += line_height(TXT);
        }
        self.y += 2.0;
    }

    pub(crate) fn button(&mut self, label: &str, highlighted: bool) -> bool {
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), ROW_H);
        self.y += h + GAP;
        self.draw_button(x, y, w, h, label, highlighted);
        self.pressed_in(x, y, w, h)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_button(&mut self, x: f32, y: f32, w: f32, h: f32, label: &str, highlighted: bool) {
        let hov = self.hovered(x, y, w, h);
        let (bg, border) = match (highlighted, hov) {
            (true, true) => (theme::ACCENT_HOVER, theme::ACCENT_BORDER),
            (true, false) => (theme::ACCENT, theme::ACCENT_BORDER),
            (false, true) => (theme::BG_HOVER, theme::BORDER_WINDOW),
            (false, false) => (theme::BG_WIDGET, theme::BORDER),
        };
        push_frame(self.v, x, y, w, h, bg, border, self.ww, self.wh);
        let b = 1.0 / ui_scale();
        push_rect(self.v, x + b, y + b, w - 2.0 * b, b, theme::HIGHLIGHT, self.ww, self.wh);
        let shown = ellipsize(label, w - 4.0, TXT);
        let tw = text_width(&shown, TXT);
        let col = if highlighted { theme::TEXT_BRIGHT } else { COL_TEXT };
        draw_text(self.v, &shown, x + (w - tw) / 2.0, y + (h - cap_height(TXT)) / 2.0, TXT, col, self.ww, self.wh);
    }

    /// Row of buttons (wrapped every `per_row`); returns the clicked index.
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
        let h = ROW_H - 4.0;
        let hov = self.hovered(x, y, self.inner_w(), h);
        let bs = 12.0;
        let by = y + (h - bs) / 2.0;
        let (bg, border) = if *value {
            (if hov { theme::ACCENT_HOVER } else { theme::ACCENT }, theme::ACCENT_BORDER)
        } else {
            (theme::BG_FIELD, if hov { theme::BORDER_WINDOW } else { theme::BORDER })
        };
        push_frame(self.v, x, by, bs, bs, bg, border, self.ww, self.wh);
        if *value {
            let cw = text_width("✓", TXT);
            draw_text_bold(self.v, "✓", x + (bs - cw) / 2.0 - 0.5, by + (bs - cap_height(TXT)) / 2.0, TXT, theme::TEXT_BRIGHT, self.ww, self.wh);
        }
        let shown = ellipsize(label, self.inner_w() - bs - 8.0, TXT);
        draw_text(self.v, &shown, x + bs + 7.0, y + (h - cap_height(TXT)) / 2.0, TXT, if hov { theme::TEXT_BRIGHT } else { COL_TEXT }, self.ww, self.wh);
        self.y += h + 2.0;
        if self.pressed_in(x, y, self.inner_w(), h) {
            *value = !*value;
            return true;
        }
        false
    }

    /// Slider with a label and value. `log`: logarithmic scale (min > 0).
    /// The value is clickable: type an exact number, Enter commits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn slider(&mut self, label: &str, value: &mut f32, min: f32, max: f32, log: bool, value_text: &str) -> bool {
        let id = self.next_id;
        self.next_id += 1;
        let editing = self.state.edit.as_ref().is_some_and(|(e, _)| *e == id);
        let shown = if editing { format!("{}_", self.state.edit.as_ref().unwrap().1) } else { value_text.to_string() };
        let tw = text_width(&shown, TXT);
        let vx = self.x0 + self.wdt - MARGIN - tw;
        let label_w = (vx - self.left() - 8.0).max(0.0);
        draw_text(self.v, &ellipsize(label, label_w, TXT), self.left(), self.y, TXT, COL_DIM, self.ww, self.wh);
        let ch = cap_height(TXT);
        let val_hov = self.hovered(vx - 4.0, self.y - 3.0, tw + 8.0, ch + 6.0);
        if editing {
            push_frame(self.v, vx - 3.0, self.y - 3.0, tw + 6.0, ch + 6.0, theme::BG_FIELD, theme::ACCENT_BORDER, self.ww, self.wh);
        } else {
            push_rect(self.v, vx, self.y + ch + 2.0, tw, 1.0 / ui_scale(), if val_hov { theme::ACCENT_BORDER } else { theme::BORDER_WINDOW }, self.ww, self.wh);
        }
        draw_text(self.v, &shown, vx, self.y, TXT, if val_hov && !editing { theme::TEXT_BRIGHT } else { COL_TEXT }, self.ww, self.wh);
        let value_hit = self.pressed_in(vx - 4.0, self.y - 3.0, tw + 8.0, ch + 6.0);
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
        self.y += ch + 7.0;
        // 14 px hit band, 4 px track in the middle, 8×14 knob.
        let (x, y, w, h) = (self.left(), self.y, self.inner_w(), 14.0);
        self.y += h + 6.0;
        let to_t = |v: f32| if log { ((v.max(min) / min).ln() / (max / min).ln()).clamp(0.0, 1.0) } else { ((v - min) / (max - min)).clamp(0.0, 1.0) };
        let from_t = |t: f32| if log { min * (max / min).powf(t) } else { min + t * (max - min) };
        let knob_w = 8.0;
        let track_w = w - knob_w;
        let hov = self.hovered(x, y, w, h);
        let dragging = matches!(self.input, UiInput::Drag(_, did) if did == id);
        let t = to_t(*value);
        push_rect(self.v, x, y + 5.0, w, 4.0, theme::TRACK, self.ww, self.wh);
        push_rect(self.v, x, y + 5.0, knob_w / 2.0 + track_w * t, 4.0, theme::ACCENT, self.ww, self.wh);
        let kx = x + track_w * t;
        let kcol = if hov || dragging { theme::TEXT_BRIGHT } else { [0.80, 0.84, 0.90, 1.0] };
        push_frame(self.v, kx, y, knob_w, h, kcol, theme::ACCENT_BORDER, self.ww, self.wh);
        let mut changed = committed;
        let pos_t = |px: f32| ((px - x - knob_w / 2.0) / track_w).clamp(0.0, 1.0);
        if self.pressed_in(x, y - 2.0, w, h + 4.0) {
            if let UiInput::Press(px, _) = self.input {
                *value = from_t(pos_t(px));
                self.grabbed_slider = Some(id);
                changed = true;
            }
        }
        if let UiInput::Drag(px, did) = self.input {
            if did == id {
                *value = from_t(pos_t(px));
                changed = true;
            }
        }
        changed
    }

    /// Grid of tiles with a colour and label (2 columns).
    pub(crate) fn swatches(&mut self, items: &[([u8; 4], &str)], selected: Option<usize>) -> Option<usize> {
        let cols = 2;
        let cw = (self.inner_w() - GAP) / cols as f32;
        let mut hit = None;
        let rh = ROW_H;
        for (k, (color, label)) in items.iter().enumerate() {
            let (col, row) = (k % cols, k / cols);
            let x = self.left() + col as f32 * (cw + GAP);
            let y = self.y + row as f32 * (rh + 3.0);
            let hov = self.hovered(x, y, cw, rh);
            let sel = selected == Some(k);
            let (bg, border) = match (sel, hov) {
                (true, _) => (theme::BG_SELECTED, theme::ACCENT_BORDER),
                (false, true) => (theme::BG_HOVER, theme::BORDER_WINDOW),
                (false, false) => (theme::BG_WIDGET, theme::BORDER),
            };
            push_frame(self.v, x, y, cw, rh, bg, border, self.ww, self.wh);
            let s = rh - 10.0;
            push_frame(self.v, x + 4.0, y + 5.0, s, s, to_rgba_f32(*color), [0.0, 0.0, 0.0, 0.6], self.ww, self.wh);
            let shown = ellipsize(label, cw - s - 12.0, TXT);
            draw_text(self.v, &shown, x + s + 9.0, y + (rh - cap_height(TXT)) / 2.0, TXT, if sel { theme::TEXT_BRIGHT } else { COL_TEXT }, self.ww, self.wh);
            if self.pressed_in(x, y, cw, rh) {
                hit = Some(k);
            }
        }
        let rows = items.len().div_ceil(cols);
        self.y += rows as f32 * (rh + 3.0) + GAP;
        hit
    }

    /// List row: status dot, text (click = select), "×" button.
    pub(crate) fn list_row(&mut self, text: &str, dot: Option<[f32; 4]>, color: [f32; 4], selected: bool) -> Option<RowHit> {
        let (x, y) = (self.left(), self.y);
        let rh = 16.0;
        let xw = 16.0;
        let bx = self.x0 + self.wdt - MARGIN - xw;
        let row_hov = self.hovered(x - 3.0, y, bx - x + 1.0, rh);
        let del_hov = self.hovered(bx, y, xw, rh);
        if selected {
            push_rect(self.v, x - 3.0, y, self.inner_w() + 6.0, rh, theme::BG_SELECTED, self.ww, self.wh);
        } else if row_hov || del_hov {
            push_rect(self.v, x - 3.0, y, self.inner_w() + 6.0, rh, theme::BG_HOVER, self.ww, self.wh);
        }
        let ty = y + (rh - cap_height(TXT)) / 2.0;
        let mut tx = x;
        if let Some(c) = dot {
            push_rect(self.v, x, y + rh / 2.0 - 3.0, 6.0, 6.0, c, self.ww, self.wh);
            tx += 11.0;
        }
        let shown = ellipsize(text, bx - tx - 4.0, TXT);
        draw_text(self.v, &shown, tx, ty, TXT, color, self.ww, self.wh);
        if del_hov {
            push_rect(self.v, bx, y + 1.0, xw, rh - 2.0, theme::DANGER_HOVER, self.ww, self.wh);
        }
        let cw = text_width("×", TXT);
        draw_text(self.v, "×", bx + (xw - cw) / 2.0, ty, TXT, if del_hov { theme::TEXT_BRIGHT } else { [0.85, 0.45, 0.45, 1.0] }, self.ww, self.wh);
        self.y += rh + 1.0;
        if self.pressed_in(bx, y, xw, rh) {
            Some(RowHit::Delete)
        } else if self.pressed_in(x - 3.0, y, bx - x + 1.0, rh) {
            Some(RowHit::Select)
        } else {
            None
        }
    }
}

/// Word wrap to `max_chars` characters per line.
pub(crate) fn wrap(text: &str, max_chars: usize) -> Vec<String> {
    let mut line = String::new();
    let mut lines = Vec::new();
    for word in text.split(' ') {
        let (ln, wn) = (line.chars().count(), word.chars().count());
        if ln > 0 && ln + 1 + wn > max_chars {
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
    lines
}

/// Sample chart with min/max range and the current value. `floor`: lower bound
/// of the scale (e.g. 0 for pressure), None: from the minimum of the samples.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_graph(v: &mut Vec<UiVertex>, x: f32, y: f32, w: f32, h: f32, values: &[f32], floor: Option<f32>, ww: f32, wh: f32) {
    push_frame(v, x, y, w, h, theme::BG_GRAPH, theme::BORDER, ww, wh);
    if values.len() < 2 {
        return;
    }
    let mut lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    if let Some(f) = floor {
        lo = lo.min(f);
    }
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(lo + 1e-6);
    // Middle line.
    push_rect(v, x + 1.0, y + h / 2.0, w - 2.0, 1.0 / ui_scale(), [1.0, 1.0, 1.0, 0.05], ww, wh);
    let n = values.len() as f32;
    let mut prev: Option<(f32, f32)> = None;
    for (k, &val) in values.iter().enumerate() {
        let px = x + 2.0 + k as f32 / (n - 1.0) * (w - 4.0);
        let py = y + h - 3.0 - (val - lo) / (hi - lo) * (h - 6.0);
        if let Some((qx, qy)) = prev {
            push_line(v, qx, qy, px, py, 1.5, theme::PLOT, ww, wh);
        }
        prev = Some((px, py));
    }
    let fmt = |v: f32| {
        let v = if v.abs() < 0.005 { 0.0 } else { v };
        if v.abs() >= 100.0 { format!("{v:.0}") } else { format!("{v:.2}") }
    };
    let (hs, ls) = (fmt(hi), fmt(lo));
    draw_text(v, &hs, x + w - 4.0 - text_width(&hs, TXT), y + 4.0, TXT, COL_DIM, ww, wh);
    draw_text(v, &ls, x + w - 4.0 - text_width(&ls, TXT), y + h - 4.0 - cap_height(TXT), TXT, COL_DIM, ww, wh);
    draw_text_bold(v, &fmt(*values.last().unwrap()), x + 5.0, y + 4.0, TXT, theme::PLOT, ww, wh);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_width_matches_drawn_extent() {
        for s in [1.0f32, 1.5, 2.0] {
            set_ui_scale(s);
            for text in ["Hello", "Brush radius", "ąę", "W"] {
                let mut v = Vec::new();
                draw_text(&mut v, text, 0.0, 0.0, TXT, COL_TEXT, 1000.0, 1000.0);
                // NDC x → px: (x + 1) / 2 * 1000.
                let max_x = v.iter().map(|p| (p.position[0] + 1.0) * 500.0).fold(0.0, f32::max);
                let w = text_width(text, TXT);
                assert!(max_x <= w + 1e-3, "{text} at {s}: drawn {max_x} > width {w}");
                assert!(max_x >= w - char_width(TXT), "{text} at {s}: drawn {max_x} much less than {w}");
            }
        }
        set_ui_scale(1.0);
    }

    #[test]
    fn glyph_points_snap_to_physical_pixels() {
        for s in [1.0f32, 1.25, 1.5, 2.0, 3.0] {
            set_ui_scale(s);
            let p = glyph_px(TXT) * s;
            assert!((p - p.round()).abs() < 1e-4, "scale {s}: glyph point {p} phys px");
        }
        set_ui_scale(1.0);
    }

    #[test]
    fn clipped_rects_are_cut_and_scroll_clicks_respect_the_band() {
        let mut v = Vec::new();
        let mut st = UiState::default();
        {
            let mut ui = ImUi::new(&mut v, &mut st, UiInput::Press(40.0, 50.0), 1000.0, 600.0);
            ui.begin_scroll(100.0, 600.0, 80.0);
            // The first button is scrolled above the band (y ≈ 24): a click at y=50 misses it.
            let hit = ui.button("hidden", false);
            assert!(!hit, "a scrolled-away widget must not take clicks");
            for _ in 0..40 {
                ui.button("row", false);
            }
            let max = ui.end_scroll();
            assert!(max > 0.0);
        }
        // No vertex of the scrolled content goes above the band (except the panel background).
        let ndc_top = 1.0 - (100.0 / 600.0) * 2.0;
        let panel_bg = 12; // panel background + edge line
        assert!(v[panel_bg..].iter().all(|p| p.position[1] <= ndc_top + 1e-4));
    }

    #[test]
    fn hovered_widget_marks_the_ui_hot() {
        let mut st = UiState { cursor: Some((40.0, 18.0)), ..Default::default() };
        let mut v = Vec::new();
        {
            let mut ui = ImUi::new(&mut v, &mut st, UiInput::None, 800.0, 600.0);
            ui.button("hover me", false);
        }
        assert!(st.hot, "cursor over a button");
        st.hot = false;
        st.cursor = Some((600.0, 18.0));
        let mut v = Vec::new();
        {
            let mut ui = ImUi::new(&mut v, &mut st, UiInput::None, 800.0, 600.0);
            ui.button("hover me", false);
        }
        assert!(!st.hot, "cursor over the world");
    }

    #[test]
    fn wrap_breaks_on_words() {
        assert_eq!(wrap("one two three", 7), vec!["one two", "three"]);
        assert_eq!(wrap("żółw ćma", 4), vec!["żółw", "ćma"]);
    }
}
