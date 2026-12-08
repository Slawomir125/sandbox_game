//! PROGRAM window: automation rules as text (one line = one rule) plus the
//! CYL/STARTER macros, a shorthand for programming an engine instead of clicking
//! every sensor. The window does not block the world: while a line is being
//! edited, a click in the world appends the cell coordinates (or #body number).

use super::*;
use crate::simulation::program::{format_rule, parse_line};

const PROGRAM_ID_BASE: u32 = 30_000;

#[derive(Default)]
pub(crate) struct ProgramWin {
    pub(crate) open: bool,
    /// Line being edited (rule index); None: a new line at the end.
    pub(crate) sel: Option<usize>,
    /// The edit field should get focus with the selected line's text this frame.
    focus: bool,
    /// Last message (text, is error?).
    msg: Option<(String, bool)>,
    help: bool,
    /// Pierwsza pokazywana linia listy.
    scroll: usize,
    /// Text with a syntax error: goes back to the edit field to be fixed.
    retry: Option<String>,
}

const HELP: &[&str] = &[
    "One line = one rule:  [OFF] CONDITION [AND CONDITION] : ACTUATOR   (letter case does not matter)",
    "Condition:  SENSOR<300   SENSOR>40   SENSOR 700-200 (window, wraps around)",
    "Sensors:  ANG720#0 (angle of body 0, period 720)  RPM#0  X#2  Y#2  LEN#3  TIME  T[X,Y] (K)  P[X,Y] (bar)  LVL[X,TOP,BOTTOM]",
    "Actuators:  VALVE X,Y   SPARK X,Y   INJECT X,Y NOZ 4 RAIL 3 DOSE 5G   HEAT X,Y R1 3KW   FAN X,Y R2 VX 10 VY 0   MOTOR J0 60RPM 20000NM   CLUTCH J1",
    "Whole cylinder:  CYL OTTO SHAFT 0 PHASE 0 IN X,Y EX X,Y INJ X,Y DOSE 5G PLUG X,Y MAXRPM 300",
    "Diesel:  CYL DIESEL SHAFT 0 IN X,Y EX X,Y INJ X,Y DOSE 0.5G GLOW X,Y MAXRPM 300     Starter:  STARTER J0 SHAFT 0 60RPM 20000NM",
    "While typing, click the world to insert X,Y (or #body). More cylinders: the same CYL line with other parts and PHASE +180 / +360 / +540.",
];

impl App {
    fn program_rect(&self, ww: f32, wh: f32) -> (f32, f32, f32, f32) {
        let x = PANEL_WIDTH_PX + 8.0;
        let w = (ww - x - 8.0).max(200.0);
        let h = (wh * 0.48).clamp(160.0, 420.0);
        (x, wh - h - 8.0, w, h)
    }

    pub(crate) fn open_program(&mut self) {
        self.program.open = true;
        self.program.sel = None;
        self.program.focus = false;
        let n = self.grid.automation_rules().len();
        self.program.scroll = n.saturating_sub(12);
    }

    /// Mouse wheel over the program window: scrolls the line list.
    pub(crate) fn program_wheel(&mut self, lines: f32, cx: f32, cy: f32, ww: f32, wh: f32) -> bool {
        if !self.program.open {
            return false;
        }
        let (x, y, w, h) = self.program_rect(ww, wh);
        if cx < x || cx >= x + w || cy < y || cy >= y + h {
            return false;
        }
        let d = (lines * 3.0).round() as isize;
        self.program.scroll = (self.program.scroll as isize - d).max(0) as usize;
        true
    }

    /// Click in the program window (true: consumed).
    pub(crate) fn program_press(&mut self, cx: f32, cy: f32, ww: f32, wh: f32) -> bool {
        if !self.program.open {
            return false;
        }
        let (x, y, w, h) = self.program_rect(ww, wh);
        if cx < x || cx >= x + w || cy < y || cy >= y + h {
            return false;
        }
        let mut scratch = Vec::new();
        self.run_program(&mut scratch, UiInput::Press(cx, cy), ww, wh);
        true
    }

    pub(crate) fn draw_program(&mut self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        if self.program.open {
            self.run_program(v, UiInput::None, ww, wh);
        }
    }

    /// Click in the world while editing a line: append "X,Y" of the cell or "#B"
    /// of the body under the cursor. Returns true when the click was used.
    pub(crate) fn program_pick(&mut self, fx: f32, fy: f32) -> bool {
        if !self.program.open {
            return false;
        }
        let Some((_, buf)) = self.ui.edit.as_mut() else { return false };
        let text = match self.grid.body_at_world(fx, fy) {
            Some(b) => format!("{b}"),
            None => format!("{},{}", fx.round().max(0.0) as usize, fy.round().max(0.0) as usize),
        };
        if !buf.is_empty() && !buf.ends_with(' ') && !buf.ends_with('#') && !buf.ends_with('[') {
            buf.push(' ');
        }
        buf.push_str(&text);
        true
    }

    fn run_program(&mut self, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) {
        let (x, y, w, h) = self.program_rect(ww, wh);
        let n = self.grid.automation_rules().len();
        let close_hov = self.ui.cursor.is_some_and(|(cx, cy)| cx >= x + w - WINDOW_TITLE_H && cx < x + w && cy >= y && cy < y + WINDOW_TITLE_H);
        let title = format!("Engine program · {n} rules · click a line to edit");
        let close = draw_window_frame(v, x, y, w, h, Some(&title), close_hov, ww, wh);
        if close_hov {
            self.ui.hot = true;
        }
        if let UiInput::Press(px, py) = input {
            if px >= close.0 && px < close.0 + close.2 && py >= close.1 && py < close.1 + close.3 {
                self.program.open = false;
                self.ui.edit = None;
                return;
            }
        }
        let mut st = std::mem::take(&mut self.ui);
        {
            let mut ui = ImUi::floating(v, &mut st, input, ww, wh, x, y + WINDOW_TITLE_H, w, PROGRAM_ID_BASE);
            self.program_body(&mut ui, y + h);
        }
        self.ui = st;
    }

    fn program_body(&mut self, ui: &mut ImUi, bottom: f32) {
        let n = self.grid.automation_rules().len();
        if self.program.help {
            for l in HELP {
                ui.text(l, COL_DIM);
            }
            ui.space(4.0);
        }
        // Line list scrolled with the wheel (room for the edit field and buttons at the bottom).
        let footer = line_height(TXT) * 2.0 + ROW_H * 2.0 + 24.0;
        let rows = (((bottom - ui.y - footer) / 17.0).max(1.0)) as usize;
        self.program.scroll = self.program.scroll.min(n.saturating_sub(rows));
        let (mut del, mut sel) = (None, None);
        for k in self.program.scroll..(self.program.scroll + rows).min(n) {
            let r = self.grid.automation_rules()[k];
            let active = self.grid.automation_rule_active(k);
            let dot = if !r.enabled { theme::DOT_OFF } else if active { theme::DOT_ACTIVE } else { theme::DOT_IDLE };
            match ui.list_row(&format!("{k:>2} {}", format_rule(&r)), Some(dot), if r.enabled { COL_TEXT } else { COL_DIM }, self.program.sel == Some(k)) {
                Some(RowHit::Delete) => del = Some(k),
                Some(RowHit::Select) => sel = Some(k),
                None => {}
            }
        }
        if n > rows {
            let txt = format!("Lines {}–{} of {n} · scroll with the mouse wheel", self.program.scroll, (self.program.scroll + rows).min(n) - 1);
            ui.text(&txt, COL_DIM);
        }
        if let Some(k) = del {
            self.grid.remove_automation_rule(k);
            self.program.sel = None;
            self.program.msg = Some((format!("Line {k} deleted"), false));
        }
        if let Some(k) = sel {
            if self.program.sel == Some(k) {
                self.program.sel = None;
            } else {
                self.program.sel = Some(k);
                self.program.focus = true;
            }
        }
        let sel = self.program.sel.filter(|&k| k < self.grid.automation_rules().len());
        let (label, mut value) = match sel {
            Some(k) => (format!("Line {k}: Enter = apply, empty = delete, Esc = cancel"), format_rule(&self.grid.automation_rules()[k])),
            None => ("New line: type, Enter = add (CYL … adds a whole cylinder)".to_string(), String::new()),
        };
        let mut focus = std::mem::take(&mut self.program.focus);
        if let Some(t) = self.program.retry.take() {
            value = t;
            focus = true;
        }
        if let Some(text) = ui.text_field_focus(&label, &value, focus) {
            self.program_commit(sel, &text);
        }
        if let Some((m, err)) = &self.program.msg {
            ui.text(m, if *err { COL_WARN } else { COL_DIM });
        }
        let help_label = if self.program.help { "Hide syntax" } else { "Show syntax" };
        match ui.choice(&["New line", help_label, "Close"], if sel.is_none() { Some(0) } else { None }, 3) {
            Some(0) => {
                self.program.sel = None;
                self.program.focus = true;
            }
            Some(1) => self.program.help = !self.program.help,
            Some(2) => {
                self.program.open = false;
                self.ui.edit = None;
            }
            _ => {}
        }
    }

    /// Test helper: like the NEW LINE button (focus on an empty new-line field).
    #[cfg(test)]
    pub(crate) fn program_press_new_line_for_test(&mut self) {
        self.program.sel = None;
        self.program.focus = true;
    }

    fn program_commit(&mut self, sel: Option<usize>, text: &str) {
        match parse_line(text) {
            Ok(rules) if rules.is_empty() => {
                if let Some(k) = sel {
                    self.grid.remove_automation_rule(k);
                    self.program.msg = Some((format!("Line {k} deleted"), false));
                }
                self.program.sel = None;
            }
            Ok(rules) => {
                let at = match sel {
                    Some(k) => {
                        self.grid.remove_automation_rule(k);
                        k
                    }
                    None => self.grid.automation_rules().len(),
                };
                let added = rules.len();
                for (i, r) in rules.into_iter().enumerate() {
                    self.grid.insert_automation_rule(at + i, r);
                }
                self.program.msg = Some((
                    match sel {
                        Some(k) => format!("Line {k} replaced by {added} rule(s)"),
                        None => format!("{added} rule(s) added as lines {at}–{}", at + added - 1),
                    },
                    false,
                ));
                let n = self.grid.automation_rules().len();
                self.program.scroll = n.saturating_sub(12);
                self.program.sel = None;
            }
            Err(e) => {
                // Text goes back to the field to be fixed (same line).
                self.program.msg = Some((format!("Error: {e}"), true));
                self.program.retry = Some(text.to_string());
            }
        }
    }
}
