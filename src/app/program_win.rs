//! Okno PROGRAM: reguły automatyki jako tekst (jedna linia = jedna
//! reguła) i makra CYL/STARTER — skrótowe programowanie silnika zamiast
//! klikania każdego czujnika. Okno nie blokuje świata: gdy edytowana jest
//! linia, klik w świat dopisuje współrzędne komórki (albo #numer bryły).

use super::*;
use crate::simulation::program::{format_rule, parse_line};

const PROGRAM_ID_BASE: u32 = 30_000;

#[derive(Default)]
pub(crate) struct ProgramWin {
    pub(crate) open: bool,
    /// Edytowana linia (indeks reguły); None — nowa linia na końcu.
    pub(crate) sel: Option<usize>,
    /// Pole edycji ma dostać fokus z tekstem wybranej linii w tej klatce.
    focus: bool,
    /// Ostatni komunikat (tekst, błąd?).
    msg: Option<(String, bool)>,
    help: bool,
    /// Pierwsza pokazywana linia listy.
    scroll: usize,
    /// Tekst z błędem składni — wraca do pola edycji do poprawienia.
    retry: Option<String>,
}

const HELP: &[&str] = &[
    "ONE LINE = ONE RULE:  [OFF] CONDITION [AND CONDITION] : ACTUATOR",
    "CONDITION: SENSOR<300  SENSOR>40  SENSOR 700-200 (WINDOW, WRAPS)",
    "SENSORS: ANG720#0 (ANGLE OF BODY 0, PERIOD 720)  RPM#0  X#2  Y#2  LEN#3  TIME  T[X,Y] K  P[X,Y] BAR  LVL[X,TOP,BOTTOM]",
    "ACTUATORS: VALVE X,Y  SPARK X,Y  INJECT X,Y NOZ 4 RAIL 3 DOSE 5G  HEAT X,Y R1 3KW  FAN X,Y R2 VX 10 VY 0  MOTOR J0 60RPM 20000NM  CLUTCH J1",
    "WHOLE CYLINDER: CYL OTTO SHAFT 0 PHASE 0 IN X,Y EX X,Y INJ X,Y DOSE 5G PLUG X,Y MAXRPM 300",
    "   DIESEL: CYL DIESEL SHAFT 0 IN X,Y EX X,Y INJ X,Y DOSE 0.5G GLOW X,Y MAXRPM 300.  STARTER J0 SHAFT 0 60RPM 20000NM",
    "WHILE TYPING, CLICK THE WORLD TO INSERT X,Y (OR #BODY). MORE CYLINDERS: SAME CYL LINE, OTHER PARTS, PHASE +180/+360/+540.",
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

    /// Klik w okno programu (true — zużyty).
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

    /// Klik w świat podczas edycji linii: dopisz "X,Y" komórki albo "#B"
    /// bryły pod kursorem. Zwraca true, gdy klik został użyty.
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
        push_rect(v, x - 2.0, y - 2.0, w + 4.0, h + 4.0, [0.35, 0.40, 0.48, 1.0], ww, wh);
        push_rect(v, x, y, w, h, [0.07, 0.08, 0.10, 0.96], ww, wh);
        let mut st = std::mem::take(&mut self.ui);
        {
            let mut ui = ImUi::floating(v, &mut st, input, ww, wh, x, y, w, PROGRAM_ID_BASE);
            self.program_body(&mut ui, y + h);
        }
        self.ui = st;
    }

    fn program_body(&mut self, ui: &mut ImUi, bottom: f32) {
        let n = self.grid.automation_rules().len();
        ui.heading(&format!("ENGINE PROGRAM - {n} RULES (CLICK A LINE TO EDIT, X DELETES)"));
        if ui.button(if self.program.help { "HIDE SYNTAX" } else { "SHOW SYNTAX" }, self.program.help) {
            self.program.help = !self.program.help;
        }
        if self.program.help {
            for l in HELP {
                ui.text(l, COL_DIM);
            }
        }
        // Lista linii z przewijaniem (miejsce na pole edycji i przyciski na dole).
        let rows = (((bottom - ui.y - 70.0) / 13.0).max(1.0)) as usize;
        self.program.scroll = self.program.scroll.min(n.saturating_sub(rows));
        let (mut del, mut sel) = (None, None);
        for k in self.program.scroll..(self.program.scroll + rows).min(n) {
            let r = self.grid.automation_rules()[k];
            let active = self.grid.automation_rule_active(k);
            let dot = if !r.enabled { [0.6, 0.15, 0.15, 1.0] } else if active { [0.3, 1.0, 0.4, 1.0] } else { [0.3, 0.3, 0.32, 1.0] };
            match ui.list_row(&format!("{k:>2} {}", format_rule(&r)), Some(dot), if r.enabled { COL_TEXT } else { COL_DIM }, self.program.sel == Some(k)) {
                Some(RowHit::Delete) => del = Some(k),
                Some(RowHit::Select) => sel = Some(k),
                None => {}
            }
        }
        if n > rows {
            if ui.button(&format!("SCROLL ({}-{} OF {n})", self.program.scroll, (self.program.scroll + rows).min(n) - 1), false) {
                self.program.scroll = if self.program.scroll + rows >= n { 0 } else { self.program.scroll + rows / 2 };
            }
        }
        if let Some(k) = del {
            self.grid.remove_automation_rule(k);
            self.program.sel = None;
            self.program.msg = Some((format!("LINE {k} DELETED"), false));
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
            Some(k) => (format!("LINE {k}: ENTER = APPLY, EMPTY = DELETE, ESC = CANCEL"), format_rule(&self.grid.automation_rules()[k])),
            None => ("NEW LINE: TYPE, ENTER = ADD (CYL ... ADDS A WHOLE CYLINDER)".to_string(), String::new()),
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
            ui.text(m, if *err { [1.0, 0.45, 0.4, 1.0] } else { COL_DIM });
        }
        if ui.button("NEW LINE", sel.is_none()) {
            self.program.sel = None;
            self.program.focus = true;
        }
        if ui.button("CLOSE PROGRAM", false) {
            self.program.open = false;
            self.ui.edit = None;
        }
    }

    /// Test: jak przycisk NEW LINE (fokus na pustym polu nowej linii).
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
                    self.program.msg = Some((format!("LINE {k} DELETED"), false));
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
                        Some(k) => format!("LINE {k} REPLACED BY {added} RULE(S)"),
                        None => format!("{added} RULE(S) ADDED AS LINES {at}-{}", at + added - 1),
                    },
                    false,
                ));
                let n = self.grid.automation_rules().len();
                self.program.scroll = n.saturating_sub(12);
                self.program.sel = None;
            }
            Err(e) => {
                // Tekst wraca do pola do poprawienia (ta sama linia).
                self.program.msg = Some((format!("ERROR: {e}"), true));
                self.program.retry = Some(text.to_string());
            }
        }
    }
}
