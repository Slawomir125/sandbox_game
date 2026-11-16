mod app;
mod gpu;
mod materials;
mod scenes;
mod simulation;
mod tools;
mod ui;
mod world;

use std::sync::Arc;
use std::time::Instant;

use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    keyboard::PhysicalKey,
    window::WindowBuilder,
};

pub(crate) use app::{VIEWPORT_H, VIEWPORT_W};
use gpu::*;
use ui::*;

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("sandbox — physics engine builder")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0))
            .build(&event_loop)
            .unwrap(),
    );

    let mut gpu = pollster::block_on(GpuState::new(window.clone()));
    let mut app = app::App::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(a) = args.first() {
        app.load_arg(a);
        app.menu = None;
    }
    if let Some(v) = args.get(1) {
        // Drugi argument (diagnostyka): widok startowy.
        let view = match v.as_str() {
            "pressure" => world::grid::ViewMode::Pressure,
            "temp" => world::grid::ViewMode::Temperature,
            "fuel" => world::grid::ViewMode::Fuel,
            _ => world::grid::ViewMode::Normal,
        };
        app.set_tab_view(app::Tab::Auto, view);
    }
    let mut rgba_buf = vec![0u8; VIEWPORT_W * VIEWPORT_H * 4];

    let mut cursor_pos = PhysicalPosition::new(0.0f64, 0.0f64);
    let mut left_down = false;
    let mut right_down = false;
    // Klik zaczął się w panelu → nie malujemy w świecie, póki trzymany.
    let mut press_in_panel = false;
    let mut dragging_slider: Option<u32> = None;
    let mut last_frame = Instant::now();
    let mut verts: Vec<UiVertex> = Vec::with_capacity(MAX_UI_VERTICES);

    event_loop
        .run(move |event, elwt| {
            elwt.set_control_flow(ControlFlow::Poll);
            let Event::WindowEvent { event, window_id } = event else { return };
            if window_id != window.id() {
                return;
            }
            let (ww, wh) = (gpu.config.width as f32, gpu.config.height as f32);
            match event {
                WindowEvent::CloseRequested => elwt.exit(),
                WindowEvent::Resized(size) => gpu.resize(size.width, size.height),
                WindowEvent::CursorMoved { position, .. } => {
                    cursor_pos = position;
                    if left_down {
                        app.popup_drag_to(position.x as f32, position.y as f32, ww, wh);
                    }
                    app.cursor_world = cursor_to_world(position.x as f32, position.y as f32, ww, wh, app.cam);
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    let pressed = state == ElementState::Pressed;
                    let (cx, cy) = (cursor_pos.x as f32, cursor_pos.y as f32);
                    match button {
                        MouseButton::Left => {
                            left_down = pressed;
                            if pressed {
                                let mut scratch = Vec::new();
                                if app.menu.is_some() {
                                    // Menu nad wszystkim: klik nie trafia w panel ani świat.
                                    press_in_panel = true;
                                    let (_, grab) = app.run_menu(&mut scratch, UiInput::Press(cx, cy), ww, wh);
                                    dragging_slider = grab;
                                    if app.quit {
                                        elwt.exit();
                                    }
                                } else if app.program_press(cx, cy, ww, wh) {
                                    // Okno programu nad światem.
                                    press_in_panel = true;
                                } else if app.popup_press(cx, cy, ww, wh) {
                                    // Okienko podglądu nad światem i panelem.
                                    press_in_panel = true;
                                } else {
                                    press_in_panel = cx < PANEL_WIDTH_PX;
                                    if press_in_panel {
                                        let (_, grab) = app.run_panel(&mut scratch, UiInput::Press(cx, cy), ww, wh);
                                        dragging_slider = grab;
                                    } else {
                                        app.world_press();
                                    }
                                }
                            } else {
                                if !press_in_panel && app.menu.is_none() {
                                    app.world_release();
                                }
                                dragging_slider = None;
                                press_in_panel = false;
                                app.popup_drag = None;
                            }
                        }
                        MouseButton::Right => right_down = pressed && cx >= PANEL_WIDTH_PX && app.menu.is_none(),
                        MouseButton::Middle if pressed && app.menu.is_none() => app.world_middle_press(),
                        _ => {}
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if event.state == ElementState::Pressed {
                        if let PhysicalKey::Code(code) = event.physical_key {
                            app.key(code, event.text.as_deref());
                        }
                    }
                }
                WindowEvent::RedrawRequested => {
                    app.win = (ww, wh);
                    let now = Instant::now();
                    let frame_dt = (now - last_frame).as_secs_f64();
                    last_frame = now;

                    app.cursor_world = cursor_to_world(cursor_pos.x as f32, cursor_pos.y as f32, ww, wh, app.cam);
                    if !press_in_panel && app.menu.is_none() {
                        app.world_hold(left_down, right_down);
                    }
                    app.step_frame(frame_dt);

                    app.render_world(&mut rgba_buf);
                    gpu.upload_world(&rgba_buf);

                    verts.clear();
                    let input = match dragging_slider {
                        Some(id) if left_down => UiInput::Drag(cursor_pos.x as f32, id),
                        _ => UiInput::None,
                    };
                    if app.menu.is_some() {
                        app.run_panel(&mut verts, UiInput::None, ww, wh);
                        app.overlay(&mut verts, ww, wh);
                        app.run_menu(&mut verts, input, ww, wh);
                    } else {
                        app.run_panel(&mut verts, input, ww, wh);
                        app.overlay(&mut verts, ww, wh);
                        app.draw_program(&mut verts, ww, wh);
                        app.draw_popups(&mut verts, ww, wh);
                    }
                    gpu.upload_ui(&verts);

                    match gpu.render(PANEL_WIDTH_PX, verts.len() as u32) {
                        Ok(_) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => gpu.resize(gpu.config.width, gpu.config.height),
                        Err(wgpu::SurfaceError::OutOfMemory) => elwt.exit(),
                        Err(e) => eprintln!("render error: {e:?}"),
                    }
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .unwrap();
}

/// Kursor (piksele okna) → punkt świata [komórki; środek komórki = liczba
/// całkowita]. None nad panelem.
fn cursor_to_world(cursor_x: f32, cursor_y: f32, window_w: f32, window_h: f32, cam: (isize, isize)) -> Option<(f32, f32)> {
    let viewport_w = window_w - PANEL_WIDTH_PX;
    if viewport_w <= 0.0 || cursor_x < PANEL_WIDTH_PX {
        return None;
    }
    let gx = cam.0 as f32 + (cursor_x - PANEL_WIDTH_PX) / viewport_w * VIEWPORT_W as f32 - 0.5;
    let gy = cam.1 as f32 + cursor_y / window_h * VIEWPORT_H as f32 - 0.5;
    Some((gx, gy))
}
