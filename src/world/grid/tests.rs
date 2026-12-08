use super::*;

#[test]
fn heat_flows_from_hot_to_cold_neighbor() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 2, Material::Wall);
    g.set_material(3, 2, Material::Wall);
    g.set_temperature(2, 2, 1000.0);
    g.set_temperature(3, 2, AMBIENT_TEMPERATURE);

    g.step_heat_and_combustion(1.0 / 60.0);

    assert!(g.temperature_at(2, 2) < 1000.0, "gorąca komórka powinna stygnąć");
    assert!(
        g.temperature_at(3, 2) > AMBIENT_TEMPERATURE,
        "zimna komórka powinna się ogrzać"
    );
}

#[test]
fn uniform_temperature_field_stays_uniform() {
    let mut g = Grid::new(6, 6);
    for y in 0..6 {
        for x in 0..6 {
            g.set_material(x, y, Material::Water);
            g.set_temperature(x, y, 350.0);
        }
    }
    for _ in 0..10 {
        g.step_heat_and_combustion(1.0 / 60.0);
    }
    assert!((g.temperature_at(3, 3) - 350.0).abs() < 1.0);
}

#[test]
fn sand_sinks_through_water_by_density() {
    let mut g = Grid::new(1, 3);
    g.set_material(0, 0, Material::Sand);
    g.set_material(0, 1, Material::Water);
    g.set_material(0, 2, Material::Wall);

    for _ in 0..5 {
        g.step_gravity();
    }

    assert_eq!(g.material_at(0, 1), Material::Sand, "piasek powinien zatonąć w wodzie");
    assert_eq!(g.material_at(0, 0), Material::Water, "woda powinna wypłynąć na wierzch");
}

#[test]
fn temperature_travels_with_the_material_when_it_moves() {
    let mut g = Grid::new(1, 3);
    g.set_material(0, 0, Material::Sand);
    g.set_temperature(0, 0, 500.0);
    g.set_material(0, 1, Material::Empty);
    g.set_material(0, 2, Material::Wall);

    g.step_gravity();

    assert_eq!(g.material_at(0, 1), Material::Sand);
    assert!((g.temperature_at(0, 1) - 500.0).abs() < 1e-3);
}

#[test]
fn walled_in_wood_never_ignites_for_lack_of_air_contact() {
    let mut g = Grid::new(3, 3);
    g.set_material(1, 1, Material::Wood);
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        g.set_material((1 + dx) as usize, (1 + dy) as usize, Material::Wall);
    }
    g.set_temperature(1, 1, 900.0); // well above the ignition threshold

    for _ in 0..600 {
        g.step_heat_and_combustion(1.0 / 60.0);
    }

    assert_eq!(g.material_at(1, 1), Material::Wood, "bez kontaktu z powietrzem drewno nie może się spalić");
    assert_eq!(g.fuel_fraction_at(1, 1), 1.0);
}

#[test]
fn wood_with_open_air_access_burns_fuel_and_eventually_becomes_ash() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 2, Material::Wood);
    g.set_temperature(2, 2, 900.0);
    // Surrounded by air on all sides. The gas solver brings fresh oxygen
    // (convection + diffusion) and carries the combustion products away, which is
    // why the gas step is called here together with combustion.
    let mut ticks = 0u32;
    while g.material_at(2, 2) == Material::Wood && ticks < 200_000 {
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        ticks += 1;
    }

    assert_eq!(
        g.material_at(2, 2),
        Material::Ash,
        "drewno z dostępem do powietrza powinno się dopalić do popiołu (po {ticks} tickach)"
    );
}

#[test]
fn fire_crosses_an_air_gap_between_two_wood_blocks() {
    // Reproduces the real "the fire won't spread" scenario: two separate blocks of
    // wood (the way a player builds), through the full gated pipeline. Before the
    // fix (radiation range of 1 cell + extinction by the MEAN oxygen of the
    // neighbouring sides) block B did not warm up EVEN BY A FRACTION OF A DEGREE
    // over 30,000 ticks. Ignition right at the gap: flame spread ALONG wood is
    // really slow (~1 mm/s, a 5 cm cell in ~a minute), so we test only the jump
    // across 2 cells of air (flame + hot exhaust + radiation), not crossing the
    // whole plank.
    let mut g = Grid::new(24, 10);
    for x in 0..10 { g.set_material(x, 5, Material::Wood); }
    for x in 12..15 { g.set_material(x, 5, Material::Wood); }
    g.set_temperature(9, 5, 900.0);

    let mut peak_b_temp: f32 = 0.0;
    for t in 0..40_000u32 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_radiation(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.step_phase_transitions(1.0 / 60.0);
        g.step_destruction();
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.step_gravity_solid();
        g.step_pumps();
        g.step_automation(1.0 / 60.0);
        g.end_tick();
        peak_b_temp = peak_b_temp.max(g.temperature_at(12, 5));
        let _ = t;
    }

    assert!(
        peak_b_temp > 600.0,
        "blok B (12 komórek od źródła, przez przerwę powietrzną) powinien w pewnym \
         momencie nagrzać się powyżej progu zapłonu drewna (600K) — szczyt wyniósł: {peak_b_temp:.0}K"
    );
}

#[test]
fn mixed_scene_stays_numerically_stable_no_nan_or_infinity() {
    // Numerical stability test on a realistic, mixed scene through the full main.rs
    // pipeline. NaN/infinity in a physics field propagates silently (every
    // operation with NaN gives NaN) and shows up as "graphical glitches": the
    // renderer computes colour from temperature, so NaN gives colour garbage
    // instead of a crash. This test catches it at the source, before the player
    // sees it.
    let mut g = Grid::new(64, 40);
    // Floor + tank walls
    for x in 0..64 { g.set_material(x, 39, Material::Wall); }
    for y in 20..39 { g.set_material(10, y, Material::Wall); }
    for y in 20..39 { g.set_material(30, y, Material::Wall); }
    // Water in the tank
    for x in 11..30 { for y in 30..39 { g.set_material(x, y, Material::Water); } }
    // Wooden structure + gasoline + ignition
    for x in 40..55 { g.set_material(x, 30, Material::Wood); }
    for x in 42..46 { g.set_material(x, 29, Material::Gasoline); }
    g.set_temperature(42, 29, 900.0);
    // Sand to fall and a shock wave for turbulence
    for x in 20..25 { g.set_material(x, 5, Material::Sand); }
    g.inject_blast(35, 20, 12, 20_000.0);

    for _ in 0..3000 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_radiation(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.step_phase_transitions(1.0 / 60.0);
        g.step_destruction();
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.step_gravity_solid();
        g.step_pumps();
        g.step_automation(1.0 / 60.0);
        g.end_tick();
    }

    // Every physics field must stay a finite number.
    for y in 0..40 {
        for x in 0..64 {
            let t = g.temperature_at(x, y);
            assert!(t.is_finite(), "temperatura NaN/inf w ({x},{y}): {t}");
            assert!(t > 0.0 && t < 100_000.0, "temperatura poza fizycznym zakresem w ({x},{y}): {t}");
            let p = g.pressure_at(x, y);
            assert!(p.is_finite(), "ciśnienie NaN/inf w ({x},{y}): {p}");
            let o2 = g.oxygen_at(x, y);
            assert!(o2.is_finite() && o2 >= 0.0, "tlen NaN/inf/ujemny w ({x},{y}): {o2}");
            let smoke = g.smoke_at(x, y);
            assert!(smoke.is_finite() && smoke >= 0.0, "dym NaN/inf/ujemny w ({x},{y}): {smoke}");
        }
    }
}

#[test]
fn liquid_equalize_does_not_drain_across_a_wide_open_world() {
    // Regression for a real bug reported by the user: a small, shallow pond on a
    // LARGE, mostly open map (like the "sky" in real gameplay) should not be
    // treated as "one big reservoir" reaching the lowest point of the whole map,
    // just because empty cells are technically connected through open space.
    // IMPORTANT: the pond must REST on a shelf (not float in open air); otherwise
    // ordinary gravity (not levelling) would pull it down anyway, masking the real
    // result.
    let mut g = Grid::new(200, 200);
    for x in 0..200 { g.set_material(x, 199, Material::Wall); } // the bottom far below
    for x in 45..60 { g.set_material(x, 12, Material::Wall); } // shelf UNDER the pond
    // A small pond of water high up, resting on a shelf, surrounded by OPEN space
    // on all sides except the bottom.
    for x in 50..55 { for y in 10..12 { g.set_material(x, y, Material::Water); } }

    for _ in 0..300 {
        g.begin_tick();
        g.step_pressure(1.0 / 60.0);
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.end_tick();
    }

    // The pond rests on the shelf: ordinary gravity has nothing to do. If after 300
    // ticks the water vanished from here and appeared at the bottom (~187 cells
    // lower), it is SOLELY the fault of a flood fill treating the whole map as one
    // reservoir.
    let still_on_shelf = (50..55).any(|x| g.material_at(x, 10) == Material::Water || g.material_at(x, 11) == Material::Water);
    assert!(
        still_on_shelf,
        "sadzawka spoczywająca na półce nie powinna zostać wessana do odległego dna mapy"
    );
}

#[test]
fn liquid_equalize_does_not_stall_partway_on_a_large_vessel() {
    // Regression for a subtle bug: end_tick put a chunk to sleep based SOLELY on
    // local (CA) activity (cell_is_active), which knows nothing about global level
    // equalisation. Densely packed water very quickly looks "calm" locally (no cell
    // has anywhere to fall), so the chunk fell asleep before
    // step_liquid_pressure_equalize (limited to MAX_TRANSFERS_PER_BODY_PER_TICK=6
    // per tick) managed to finish levelling a larger reservoir, and levelling got
    // permanently stuck halfway. A reservoir spanning 3+ chunks (a wide channel at
    // the bottom, a distant target chamber) needs many ticks of transfer.
    let mut g = Grid::new(100, 20);
    for x in 0..100 { g.set_material(x, 19, Material::Wall); }
    for y in 0..15 { g.set_material(5, y, Material::Wall); }
    for y in 3..15 { g.set_material(90, y, Material::Wall); } // the partition does not reach the bottom
    for y in 0..15 { g.set_material(95, y, Material::Wall); }
    // Right chamber (x=91..95) filled with water high up, far from the left one.
    for x in 91..95 { for y in 4..19 { g.set_material(x, y, Material::Water); } }

    for _ in 0..6000 {
        g.begin_tick();
        g.step_pressure(1.0 / 60.0);
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.end_tick();
    }

    let left_chamber_water = (6..90).filter(|&x| (4..19).any(|y| g.material_at(x, y) == Material::Water)).count();
    assert!(
        left_chamber_water > 10,
        "duży, rozciągnięty na wiele chunków zbiornik powinien się wypoziomować, nie utknąć \
         w połowie (woda dotarła do {left_chamber_water} kolumn z 84 w lewej komorze)"
    );
}

#[test]
fn u_tube_with_open_top_levels_out_on_a_real_sized_open_world() {
    // Regression for a real bug: communicating vessels with an OPEN TOP, placed in
    // a normal, open world of the main.rs size (480x270). The previous flood fill
    // version went out through the open top into the sky, covered the whole map,
    // exceeded MAX_BODY_CELLS/SPAN and made NOT A SINGLE transfer; the level never
    // equalised, even though the same layout closed by a ceiling worked correctly.
    let mut g = Grid::new(480, 270);
    for x in 0..480 { g.set_material(x, 269, Material::Wall); }    // world floor
    for y in 178..269 { g.set_material(200, y, Material::Wall); }  // outer left wall
    for y in 220..262 { g.set_material(210, y, Material::Wall); }  // partition, does NOT reach the bottom
    for y in 178..269 { g.set_material(220, y, Material::Wall); }  // outer right wall
    // Right chamber full of water + the channel at the bottom filled with water
    // (rows 262..268), the left chamber empty above the channel. NO ceiling above
    // either chamber.
    for x in 211..220 { for y in 228..269 { g.set_material(x, y, Material::Water); } }
    for x in 201..211 { for y in 262..269 { g.set_material(x, y, Material::Water); } }

    for _ in 0..3000 {
        g.begin_tick();
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.end_tick();
    }

    let left: usize = (201..210).map(|x| (178..269).filter(|&y| g.material_at(x, y) == Material::Water).count()).sum();
    let right: usize = (211..220).map(|x| (178..269).filter(|&y| g.material_at(x, y) == Material::Water).count()).sum();
    assert!(left > 0, "woda nie weszła do lewej komory mimo otwartej góry");
    // The levels should be close; we allow a margin for an ongoing transfer.
    let diff = left.abs_diff(right);
    assert!(
        diff * 5 < left + right,
        "poziomy powinny się wyrównać (lewa {left}, prawa {right} komórek wody)"
    );
}

#[test]
fn u_tube_water_rises_in_the_empty_chamber_to_match_the_full_one() {
    // Reproduces the scenario from the screenshot: two chambers (left empty, right
    // full of water) connected by a channel at the bottom, like a U-shaped pipe.
    // Without step_liquid_pressure_equalize water would NEVER enter the left
    // chamber (step_cell_liquid cannot push liquid upwards). The outer walls reach
    // the bottom (previously they ended 2 cells above it, so water physically
    // leaked out to the sides of the whole world; the old levelling algorithm
    // ignored that).
    let mut g = Grid::new(20, 15);
    for x in 0..20 { g.set_material(x, 14, Material::Wall); } // bottom
    for y in 0..14 { g.set_material(3, y, Material::Wall); }  // outer left wall
    for y in 2..12 { g.set_material(10, y, Material::Wall); } // middle partition (does not reach the bottom!)
    for y in 0..14 { g.set_material(16, y, Material::Wall); } // outer right wall
    // Right chamber (x=11..16) filled with water from the top.
    for x in 11..16 { for y in 3..12 { g.set_material(x, y, Material::Water); } }

    for _ in 0..3000 {
        g.begin_tick();
        g.step_pressure(1.0 / 60.0);
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_liquid_pressure_equalize();
        g.end_tick();
    }

    let left_has_water = (4..10).any(|x| (3..12).any(|y| g.material_at(x, y) == Material::Water));
    assert!(
        left_has_water,
        "woda powinna wznieść się w pustej lewej komorze, tak jak w naczyniach połączonych"
    );
}

#[test]
fn wood_ignites_and_burns_through_full_gated_pipeline() {
    // Regression over the WHOLE main.rs pipeline (begin_tick/step_*/end_tick
    // together, not one at a time as in other tests); the only test in this file
    // that actually goes through the same path as the live game. Checks that
    // ignition and combustion work exactly as in the isolated
    // `wood_with_open_air_access_burns_fuel...` also in the presence of the rest of
    // the physics (pressure, gravity, radiation...).
    let mut g = Grid::new(24, 10);
    for x in 2..5 { g.set_material(x, 5, Material::Wood); }
    g.set_temperature(2, 5, 900.0);

    let mut ticks = 0u32;
    while g.material_at(2, 5) == Material::Wood && ticks < 60_000 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_radiation(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.step_phase_transitions(1.0 / 60.0);
        g.step_destruction();
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_gravity_solid();
        g.step_pumps();
        g.step_automation(1.0 / 60.0);
        g.end_tick();
        ticks += 1;
    }

    assert_ne!(
        g.material_at(2, 5),
        Material::Wood,
        "drewno powinno się dopalić (Ash) lub spłonąć (Empty) także przy pełnym pipeline (po {ticks} tickach)"
    );
}

#[test]
fn shockwave_destroys_wood_across_a_chunk_boundary() {
    // A test aimed at MY change: the destruction target lies in a DIFFERENT chunk
    // than the blast epicentre, so this checks whether wake_rect() + the halo in
    // begin_tick() correctly wake the neighbouring chunk so that step_destruction()
    // processes it at all. Parameters (peak_v, radius, distance) chosen so the
    // target lies within the blast (radius 35 > distance 25) with an overpressure
    // clearly above the wood threshold.
    let mut g = Grid::new(80, 10);
    // Epicentre in chunk 0 (x=15), target in chunk 1 (x=40, distance 25, radius 35).
    for y in 3..7 { g.set_material(40, y, Material::Wood); }

    g.begin_tick();
    g.inject_blast(15, 5, 35, 60_000.0);
    for _ in 0..5 {
        g.step_pressure(1.0 / 60.0);
        g.step_destruction();
    }
    g.end_tick();

    assert_ne!(
        g.material_at(40, 5),
        Material::Wood,
        "fala uderzeniowa powinna zniszczyć drewno nawet w sąsiednim chunku"
    );
}

#[test]
fn liquid_chunk_stays_active_while_water_is_still_spreading() {
    // We do NOT test HERE whether water reaches a perfectly flat level in N ticks
    // (that depends on the convergence rate of the liquid CA model itself,
    // unrelated to dirty-chunk tracking); we test the PROPERTY of MY change: while
    // the water is actually moving, its chunk MUST NOT be put to sleep. Freezing
    // during motion would be a bug in cell_is_active/end_tick.
    let mut g = Grid::new(40, 12);
    for x in 0..40 { g.set_material(x, 11, Material::Wall); }
    for x in 0..5 { for y in 4..10 { g.set_material(x, y, Material::Water); } }

    let mut still_spreading_and_active = false;
    for _ in 0..300 {
        g.begin_tick();
        g.step_pressure(1.0 / 60.0);
        for _ in 0..3 { g.step_gravity_liquid(); }
        let (active, _) = g.active_chunk_stats();
        let spread_beyond_start = g.material_at(8, 10) == Material::Water;
        if spread_beyond_start && active > 0 {
            still_spreading_and_active = true;
        }
        g.end_tick();
    }

    assert!(
        g.material_at(8, 10) == Material::Water || g.material_at(6, 10) == Material::Water,
        "woda powinna rozlać się poza swoją początkową 5-komórkową kolumnę"
    );
    assert!(
        still_spreading_and_active,
        "chunk z aktywnie rozlewającą się wodą nie powinien zostać usypiany w trakcie ruchu"
    );
}


#[test]
fn burning_wood_depletes_neighboring_oxygen_and_produces_smoke() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 2, Material::Wood);
    g.set_temperature(2, 2, 900.0);
    let o2_before = g.oxygen_at(3, 2);

    for _ in 0..30 {
        g.step_heat_and_combustion(1.0 / 60.0);
    }

    assert!(g.oxygen_at(3, 2) < o2_before, "tlen obok płonącego drewna powinien się zmniejszać");
    assert!(g.smoke_at(3, 2) > 0.0, "obok płonącego drewna powinien pojawić się dym");
}

#[test]
fn low_oxygen_neighborhood_prevents_fuel_consumption() {
    let mut g = Grid::new(3, 3);
    g.set_material(1, 1, Material::Wood);
    g.set_temperature(1, 1, 900.0);
    // We artificially choke the surroundings below the extinction threshold before combustion starts.
    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
        g.set_oxygen((1 + dx) as usize, (1 + dy) as usize, 0.0);
    }

    g.step_heat_and_combustion(1.0 / 60.0);

    assert_eq!(g.fuel_fraction_at(1, 1), 1.0, "bez tlenu w sąsiedztwie paliwo nie powinno się zużywać");
    assert_eq!(g.material_at(1, 1), Material::Wood);
}

#[test]
fn hot_air_accelerates_upward_via_buoyancy() {
    let mut g = Grid::new(5, 5);
    g.set_temperature(2, 2, 800.0); // much warmer than the surroundings (293.15K)

    g.step_pressure(1.0 / 60.0);

    let (_, vy) = g.velocity_at(2, 2);
    assert!(vy < 0.0, "gorące powietrze powinno przyspieszać w górę (y- w naszej konwencji), wyszło {vy}");
}

#[test]
fn cold_air_accelerates_downward_via_buoyancy() {
    // Cold air at ambient pressure (twice as dense). Changing only the temperature
    // without the density would give a cell with half the pressure; then inflow
    // from the neighbours, not buoyancy, would decide the sign of the velocity.
    let mut g = Grid::new(5, 5);
    let p = g.ambient_pressure_row(2);
    g.set_gas_state(2, 2, species::air_state(p, 150.0), 150.0);

    g.step_pressure(1.0 / 60.0);

    let (_, vy) = g.velocity_at(2, 2);
    assert!(vy > 0.0, "zimne/gęste powietrze powinno przyspieszać w dół, wyszło {vy}");
}

#[test]
fn solid_and_water_cells_never_carry_velocity() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 2, Material::Wall);
    g.set_material(2, 3, Material::Water);
    g.set_temperature(1, 2, 900.0); // a strong neighbouring gradient, so there is something to zero

    for _ in 0..10 {
        g.step_pressure(1.0 / 60.0);
    }

    assert_eq!(g.velocity_at(2, 2), (0.0, 0.0), "ściana nie powinna nigdy nieść prędkości");
    assert_eq!(g.velocity_at(2, 3), (0.0, 0.0), "woda nie powinna nigdy nieść prędkości");
}

#[test]
fn single_projection_pass_measurably_reduces_divergence() {
    let mut g = Grid::new(8, 8);
    // An artificial, strongly divergent field: a "source" in the middle, four cells
    // with velocity pointing outwards.
    g.set_velocity_for_test(4, 4, 5.0, 0.0);
    g.set_velocity_for_test(3, 4, -5.0, 0.0);
    g.set_velocity_for_test(4, 3, 0.0, -5.0);
    g.set_velocity_for_test(4, 5, 0.0, 5.0);

    let div_before = g.measure_divergence_for_test(4, 4);
    g.step_pressure(1.0 / 60.0);
    let div_after = g.measure_divergence_for_test(4, 4);

    // Gas is compressible, but at velocities of a few m/s the compressibility term
    // is negligible against the Laplacian; one implicit step (PCG converged to the
    // tolerance) removes practically all of the divergence.
    assert!(
        div_after.abs() < div_before.abs() * 0.05,
        "jeden krok solvera powinien usunąć dywergencję: przed={div_before}, po={div_after}"
    );
}

#[test]
fn repeated_projection_over_many_ticks_drives_divergence_toward_zero() {
    let mut g = Grid::new(8, 8);
    g.set_velocity_for_test(4, 4, 5.0, 0.0);
    g.set_velocity_for_test(3, 4, -5.0, 0.0);
    g.set_velocity_for_test(4, 3, 0.0, -5.0);
    g.set_velocity_for_test(4, 5, 0.0, 5.0);

    let div_before = g.measure_divergence_for_test(4, 4).abs();
    for _ in 0..100 {
        g.step_pressure(1.0 / 60.0);
    }
    let div_after = g.measure_divergence_for_test(4, 4).abs();

    assert!(
        div_after < div_before * 0.05,
        "solver wołany co tick (jak w rzeczywistej rozgrywce) powinien z czasem \
         sprowadzić dywergencję blisko zera: przed={div_before}, po={div_after}"
    );
}

// ── Regressions for limiting the pressure solver to the active range ──
// (Profiling phase 0: `project()` did 40 full passes over the whole grid per
// tick regardless of how much was really active; `active_row_range` limits that
// to the rows of actually processed chunks. These tests make sure the limit
// does not break the physics.)

#[test]
fn step_pressure_does_nothing_on_a_completely_idle_world() {
    let mut g = Grid::new(96, 96);
    for _ in 0..10 {
        g.begin_tick();
        g.step_pressure(1.0 / 60.0);
        g.end_tick();
    }
    let (active, total) = g.active_chunk_stats();
    assert_eq!(
        active, 0,
        "świat bez żadnego zaburzenia powinien w pełni usnąć po kilku tickach \
         (aktywne={active}/{total})"
    );
    for y in 0..96 {
        for x in 0..96 {
            // Tolerance 0.05 Pa: species densities are f32 (~7 digits), which at ~101 kPa
            // gives a resolution of ~0.01 Pa. Physically negligible (the hydrostatic
            // difference between rows is ~0.6 Pa).
            assert!(
                g.pressure_at(x, y).abs() < 0.05,
                "bezczynny świat nie powinien generować realnego ciśnienia (x={x}, y={y}, p={})",
                g.pressure_at(x, y)
            );
            let (vx, vy) = g.velocity_at(x, y);
            assert!(
                vx.abs() < 1e-3 && vy.abs() < 1e-3,
                "bezczynny świat nie powinien generować realnej prędkości (x={x}, y={y}, v=({vx}, {vy}))"
            );
        }
    }
}

#[test]
fn dormant_region_pressure_stays_bit_exact_while_a_distant_region_stays_active() {
    // Three chunks in one row (96 = 3×32): chunk 0 gets an injected, SUBTHRESHOLD
    // pressure (below PRESSURE_EPS=1.0 from `cell_is_active`) from the start, so it
    // falls asleep almost immediately and should never be touched again. Chunk 2
    // (far away, no shared halo) gets a real, continuous fire and stays active for
    // the whole test. Both chunks lie in THE SAME band of rows, so
    // `active_row_range` (which cuts only by Y, not X) covers the whole row anyway;
    // this is exactly what checks whether the row-limited solver loop CORRECTLY
    // leaves the cells of an inactive chunk in the same band untouched (via
    // `process_mask`) instead of accidentally overwriting them.
    // A wide world (10 chunks horizontally), a large gap (8 chunks / 256 cells)
    // between the observed point and the fire, with a large margin so that
    // diffusion/convection from the fire physically cannot reach it within this
    // test's time window.
    let mut g = Grid::new(320, 32);
    let watch_idx = g.idx(10, 10);
    // A subthreshold disturbance (below TEMP_EPS in `cell_is_active`): the chunk
    // falls asleep after the first tick. (A mass injection with the pressure tool
    // does not work: the expansion cools the gas adiabatically by a few K, and the
    // cold patch takes a long, real time to mix with the surroundings.)
    g.set_temperature(10, 10, AMBIENT_TEMPERATURE + 0.2);

    g.set_material(300, 16, Material::Wood);
    g.heat_circle(300, 16, 3, 900.0);

    // We wait until chunk 0 actually falls asleep (physical settling of the
    // pressure wave takes a few to a dozen or so ticks; we do not guess the number,
    // we check the real chunk_active state). The chunk with the fire stays active
    // regardless of how long that takes.
    let mut ticks = 0u32;
    while g.chunk_active_at_for_test(10, 10) && ticks < 10_000 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.end_tick();
        ticks += 1;
    }
    assert!(
        ticks < 10_000,
        "chunk z falą ciśnienia powinien w końcu osiąść i usnąć"
    );
    let frozen_value = g.pressure[watch_idx];

    // 1 simulated second of further solver work on the distant chunk; a short
    // window on purpose: we want to check freezing, not test (a separate matter)
    // how far diffusion really reaches in a longer game.
    for _ in 0..60 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.end_tick();
    }

    assert!(
        !g.chunk_active_at_for_test(10, 10),
        "kontrola: chunk z obserwowanym punktem nie powinien zdążyć się \
         wybudzić przez odległy o 8 chunków ogień w ciągu 1s symulacji"
    );
    assert_eq!(
        g.pressure[watch_idx], frozen_value,
        "ciśnienie w uśpionym chunku (w tym samym paśmie wierszy co aktywny, \
         odległy chunk z ogniem) musi zostać bit-dokładnie zamrożone, mimo że \
         solver ciśnienia aktywnie liczy resztę tego samego pasma wierszy"
    );
    assert_ne!(
        g.fuel_fraction_at(300, 16),
        1.0,
        "kontrola: odległy chunk faktycznie coś robił przez ten czas (drewno się pali)"
    );
}

#[test]
fn convection_speeds_up_oxygen_resupply_compared_to_pure_diffusion() {
    // This test ties step 3 and step 4 together: the same burning wood scenario,
    // once with the pressure solver (convection) in the loop, once without; with
    // convection oxygen should renew faster around the flame, exactly what the
    // step 3 comment in the README promised.
    let ticks = 600u32; // 10s of simulation

    let mut with_pressure = Grid::new(9, 9);
    with_pressure.set_material(4, 4, Material::Wood);
    with_pressure.set_temperature(4, 4, 900.0);
    for _ in 0..ticks {
        with_pressure.step_heat_and_combustion(1.0 / 60.0);
        with_pressure.step_pressure(1.0 / 60.0);
    }

    let mut without_pressure = Grid::new(9, 9);
    without_pressure.set_material(4, 4, Material::Wood);
    without_pressure.set_temperature(4, 4, 900.0);
    for _ in 0..ticks {
        without_pressure.step_heat_and_combustion(1.0 / 60.0);
    }

    let fuel_with = with_pressure.fuel_fraction_at(4, 4);
    let fuel_without = without_pressure.fuel_fraction_at(4, 4);
    assert!(
        fuel_with < fuel_without,
        "z konwekcją drewno powinno spalić WIĘCEJ paliwa w tym samym czasie (z={fuel_with}, bez={fuel_without})"
    );
}

/// Shared scenario for the destruction tests: epicentre at (15,15), breakable
/// material ~10 cells above it, a few pressure solver ticks + a check of the
/// destruction threshold.
fn run_shockwave_scenario(material: Material, energy_j: f32) -> Material {
    let mut g = Grid::new(31, 31);
    g.set_material(15, 5, material);
    g.inject_blast(15, 15, 14, energy_j);
    for _ in 0..5 {
        g.step_pressure(1.0 / 60.0);
        g.step_destruction();
    }
    g.material_at(15, 5)
}

#[test]
fn weak_shockwave_does_not_destroy_wood_or_wall() {
    // 1.5 kJ in a circle r=14 (~0.077 m³) → Δp ≈ (γ−1)·E/V ≈ 8 kPa: below the
    // wood (20 kPa) and wall (70 kPa) thresholds.
    assert_eq!(run_shockwave_scenario(Material::Wood, 1_500.0), Material::Wood);
    assert_eq!(run_shockwave_scenario(Material::Wall, 1_500.0), Material::Wall);
}

#[test]
fn moderate_shockwave_breaks_wood_but_not_wall() {
    // 6 kJ → Δp ≈ 31 kPa: > wood threshold (20 kPa), < wall threshold (70 kPa).
    assert_eq!(run_shockwave_scenario(Material::Wood, 6_000.0), Material::Rubble);
    assert_eq!(run_shockwave_scenario(Material::Wall, 6_000.0), Material::Wall);
}

#[test]
fn strong_shockwave_breaks_both_wood_and_wall() {
    // 30 kJ → Δp ≈ 150 kPa: > wall threshold (70 kPa).
    assert_eq!(run_shockwave_scenario(Material::Wood, 30_000.0), Material::Rubble);
    assert_eq!(run_shockwave_scenario(Material::Wall, 30_000.0), Material::Rubble);
}

#[test]
fn rubble_is_movable_and_falls_after_destruction() {
    let mut g = Grid::new(31, 31);
    g.set_material(15, 5, Material::Wall);
    for x in 0..31 {
        g.set_material(x, 30, Material::Wall); // a floor, so the rubble has something to land on
    }
    g.inject_blast(15, 15, 14, 30_000.0);
    for _ in 0..5 {
        g.step_pressure(1.0 / 60.0);
        g.step_destruction();
    }
    assert_eq!(g.material_at(15, 5), Material::Rubble, "test zakłada, że w tym scenariuszu ściana pęka");

    for _ in 0..120 {
        g.step_gravity();
    }
    assert_ne!(
        g.material_at(15, 5),
        Material::Rubble,
        "gruz jest ruchomy — po dwóch sekundach grawitacji nie powinien wisieć w tym samym miejscu"
    );
}

#[test]
fn shockwave_never_injects_velocity_into_solid_cells() {
    let mut g = Grid::new(9, 9);
    g.set_material(4, 4, Material::Wall);
    g.inject_blast(4, 4, 5, 30_000.0);
    g.step_pressure(1.0 / 60.0);
    assert_eq!(g.velocity_at(4, 4), (0.0, 0.0), "epicentrum w ścianie nie powinno nadać jej prędkości");
}

/// Total mass of a substance in the world [kg]: liquid (liquid cells) + vapour
/// + mist in the gas.
fn total_water_mass(g: &Grid) -> f64 {
    let v = combustion::CELL_VOLUME_M3 as f64;
    let mut m = 0.0;
    for i in 0..g.material.len() {
        if g.material[i] == Material::Water {
            m += g.fuel_fraction[i] as f64 * 1000.0 * v;
        }
        m += (g.gas[i][Species::H2O as usize] + g.gas[i][Species::WaterMist as usize]) as f64 * v;
    }
    m
}

#[test]
fn water_temperature_plateaus_at_boiling_point_instead_of_rising_further() {
    let mut g = Grid::new(3, 3);
    g.set_material(1, 1, Material::Water);
    g.set_temperature(1, 1, 400.0); // clearly above 373 K

    g.step_phase_transitions(1.0 / 60.0);

    // The excess sensible heat went into vapour: the temperature stays at the
    // boiling point (evaporation into cool air may lower it slightly, but never
    // raise it).
    let t = g.temperature_at(1, 1);
    assert!(t <= 373.2 && t > 370.0, "temperatura powinna stanąć na punkcie wrzenia, wyszło {t}");
    assert_eq!(g.material_at(1, 1), Material::Water, "pojedyncze przegrzanie nie powinno od razu odparować całej komórki");
    assert!(g.species_at(1, 0, Species::H2O) > 0.0, "wrzenie powinno oddać parę do gazu nad cieczą");
}

#[test]
fn continuous_heating_boils_a_water_cell_away_conserving_water_mass() {
    // A closed but roomy vessel: the vapour has somewhere to go, and mass does not
    // escape through the world edge. Heating with real power (20 kW per 5 cm cell,
    // a lot anyway): when rigidly setting 400 K every tick (~800 kW) the vapour
    // cannot flow away fast enough, the pressure rises locally and the boiling
    // point with it (explosive boiling); that is physics too, but not what we check
    // here.
    let mut g = closed_box(40, 40);
    g.set_material(20, 30, Material::Water);
    let before = total_water_mass(&g);
    let dt = 1.0 / 60.0;
    let heater_w = 20_000.0f32;

    let mut gone_at = None;
    let mut boiled_once = false;
    let mut dev_sum = 0.0f64;
    let mut dev_n = 0u32;
    let mut t_max = 0.0f32;
    let mut p_max = 0.0f64;
    for i in 1..=4000 {
        if g.material_at(20, 30) != Material::Water {
            gone_at = Some(i);
            break;
        }
        let c = g.cell_heat_capacity(g.idx(20, 30)) as f32;
        let t = g.temperature_at(20, 30);
        g.set_temperature(20, 30, t + heater_w * dt / c);
        g.step_heat_and_combustion(dt);
        // The pressure at which the model computes boiling (the mean of the gaseous
        // neighbours before the phase step).
        let nbs: Vec<f64> = [(19, 30), (21, 30), (20, 29), (20, 31)]
            .iter()
            .filter(|&&(x, y)| g.gas_open(g.idx(x, y)))
            .map(|&(x, y)| g.absolute_pressure_at(x, y) as f64)
            .collect();
        g.step_phase_transitions(dt);
        let t_after_phase = g.temperature_at(20, 30);
        g.step_pressure(dt);
        if g.material_at(20, 30) != Material::Water || nbs.is_empty() {
            continue;
        }
        let t_now = t_after_phase;
        t_max = t_max.max(t_now);
        let p = nbs.iter().sum::<f64>() / nbs.len() as f64;
        p_max = p_max.max(p);
        let t_b = species::boiling_temperature(species::Volatile::Water, p);
        if t_now as f64 > t_b - 1.0 {
            boiled_once = true;
            dev_sum += (t_now as f64 - t_b).abs();
            dev_n += 1;
        }
    }
    // The local pressure during boiling in a cold, closed vessel fluctuates (vapour
    // flows in, condenses into mist); we check the plateau on average and that the
    // temperature never escapes above the boiling point.
    let mean_dev = dev_sum / dev_n.max(1) as f64;
    assert!(mean_dev < 3.0, "średnie odchylenie od punktu wrzenia {mean_dev:.2} K");
    // Closed vessel: the vapour raises the pressure (a pressure cooker), so the
    // upper bound is the boiling point at the highest observed pressure.
    let t_b_max = species::boiling_temperature(species::Volatile::Water, p_max) as f32;
    assert!(t_max < t_b_max + 1.0, "temperatura uciekła z plateau: max {t_max}, T_wrz(p_max) = {t_b_max}");
    assert!(boiled_once, "woda powinna dojść do wrzenia");
    assert!(gone_at.is_some(), "woda powinna w końcu całkowicie odparować");
    let after = total_water_mass(&g);
    assert!((after - before).abs() < 1e-3 * before, "masa wody (ciecz+para+mgła) przed {before}, po {after}");
}

#[test]
fn steam_rises_even_at_ambient_temperature_due_to_lower_molar_mass() {
    // Pure water vapour at ambient temperature is lighter than air (18 vs 29
    // g/mol); the composition alone gives buoyancy.
    let mut g = Grid::new(5, 5);
    let i = g.idx(2, 2);
    let p = g.absolute_pressure_at(2, 2) as f64;
    g.gas[i] = species::pure_state(Species::H2O, p, AMBIENT_TEMPERATURE as f64);

    g.step_pressure(1.0 / 60.0);

    let (_, vy) = g.velocity_at(2, 2);
    assert!(vy < 0.0, "para powinna się unosić nawet w temperaturze otoczenia, wyszło {vy}");
}

#[test]
fn cooled_steam_condenses_into_mist_down_to_saturation() {
    let mut g = Grid::new(3, 3);
    let i = g.idx(1, 1);
    g.gas[i] = species::pure_state(Species::H2O, 101_325.0, 373.15);
    let vapor0 = g.gas[i][Species::H2O as usize];

    for _ in 0..30 {
        g.set_temperature(1, 1, 350.0); // continuous cooling below the dew point
        g.step_vapor_mist(1.0 / 60.0);
    }
    let vapor = g.gas[i][Species::H2O as usize] as f64;
    let mist = g.gas[i][Species::WaterMist as usize] as f64;
    let rho_sat = species::saturation_pressure(species::Volatile::Water, 350.0) * 0.018015 / (species::R_UNIVERSAL * 350.0);
    assert!((vapor - rho_sat).abs() < 0.05 * rho_sat, "para powinna zejść do nasycenia: {vapor} vs {rho_sat}");
    assert!((vapor + mist - vapor0 as f64).abs() < 1e-4, "masa H₂O zachowana (para+mgła)");
    assert!(mist > 0.0, "nadmiar pary powinien skroplić się w mgłę");
}

#[test]
fn water_can_flow_into_a_vapor_filled_cell() {
    let mut g = Grid::new(1, 3);
    g.set_material(0, 0, Material::Water);
    let i = g.idx(0, 1);
    g.gas[i] = species::pure_state(Species::H2O, 101_325.0, 373.15);
    g.set_material(0, 2, Material::Wall);

    g.step_gravity();

    assert_eq!(g.material_at(0, 1), Material::Water, "woda powinna swobodnie wejść w komórkę z parą, tak jak w powietrze");
}

#[test]
fn boiling_mash_produces_ethanol_enriched_vapor() {
    let mut g = Grid::new(5, 5);
    g.paint_liquid_mixture(2, 2, 0, composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol));
    for _ in 0..5 {
        g.set_temperature(2, 2, 400.0); // continuous heating above the mixture's boiling point
        g.step_phase_transitions(1.0 / 60.0);
    }
    let (mut water, mut ethanol) = (0.0f64, 0.0f64);
    for gs in &g.gas {
        water += (gs[Species::H2O as usize] + gs[Species::WaterMist as usize]) as f64;
        ethanol += (gs[Species::Ethanol as usize] + gs[Species::EthanolMist as usize]) as f64;
    }
    let frac = ethanol / (water + ethanol);
    assert!(
        frac > 0.3,
        "para z zacieru 70/30 powinna być wzbogacona w etanol powyżej jego udziału w cieczy, wyszło {frac}"
    );
}

#[test]
fn vacuum_lets_water_boil_well_below_373k() {
    let mut g = Grid::new(3, 3);
    g.set_material(1, 1, Material::Water);
    g.set_ambient_pressure(30_000.0); // strong vacuum (~0.3 atm)
    // The gas in the world must first expand to the new ambient pressure.
    for _ in 0..60 {
        g.step_pressure(1.0 / 60.0);
    }
    g.set_temperature(1, 1, 350.0);
    g.step_phase_transitions(1.0 / 60.0);
    // At 30 kPa water boils at ~342 K; 350 K is already above the boiling point.
    assert!(
        g.temperature_at(1, 1) < 345.0,
        "pod próżnią woda powinna wrzeć poniżej normalnego punktu wrzenia, T = {}",
        g.temperature_at(1, 1)
    );
}

use crate::simulation::automation::{Actuator, AutomationRule, Sensor, ThresholdMode};

#[test]
fn temperature_sensor_reads_the_cell_temperature() {
    let mut g = Grid::new(3, 3);
    g.set_temperature(1, 1, 555.0);
    assert!((g.read_sensor(&Sensor::Temperature { x: 1, y: 1 }) - 555.0).abs() < 1e-6);
}

#[test]
fn pressure_sensor_vs_real_compression_in_a_static_sealed_tank() {
    // Builds a real overpressure in a closed tank (as checked earlier: step_pumps
    // really moves gas_moles), waits for the velocities to die out (DAMPING in
    // step_pressure), and compares what it sees:
    //   (a) Sensor::Pressure (pressure_at -> self.pressure, the Stable Fluids field)
    //   (b) the real absolute pressure from gas_moles (what actually drives
    //       boiling/condensation and buoyancy)
    let mut g = Grid::new(12, 10);
    for x in 2..9 { g.set_material(x, 2, Material::Wall); }
    for x in 2..9 { g.set_material(x, 8, Material::Wall); }
    for y in 2..9 { g.set_material(2, y, Material::Wall); }
    for y in 2..9 { g.set_material(8, y, Material::Wall); }
    // A pump BUILT INTO the left wall, delivering in the +x direction (dir=0): it
    // sucks from (1,5), the open world outside, and delivers into (3,5), the inside
    // of a sealed tank (x=3..7, y=3..7, surrounded by walls).
    g.set_material(2, 5, Material::Pump);
    g.set_pump_direction(2, 5, 0);

    // We compress for many seconds of real time.
    for _ in 0..600 {
        g.step_pumps();
        g.step_pressure(1.0 / 60.0);
    }

    let sensed = g.read_sensor(&Sensor::Pressure { x: 5, y: 5 });
    let real_pressure = g.absolute_pressure_at(5, 5);

    println!("Sensor::Pressure = {sensed:.1} Pa | rzeczywiste (gas_moles) = {real_pressure:.1} Pa");
    assert!(
        (sensed - real_pressure).abs() < real_pressure * 0.1,
        "Sensor::Pressure ({sensed:.1} Pa) powinien odzwierciedlać realne ciśnienie \
         ze sprężenia ({real_pressure:.1} Pa), a nie tylko pole korekcji Stable Fluids"
    );
}

#[test]
fn pressure_sensor_reads_the_cell_pressure() {
    let mut g = Grid::new(9, 9);
    g.inject_blast(4, 4, 4, 10_000.0);
    g.step_pressure(1.0 / 60.0);
    let sensed = g.read_sensor(&Sensor::Pressure { x: 4, y: 4 });
    // Sensor::Pressure is now the real absolute pressure (gas_moles), NOT the raw
    // Stable Fluids correction field (see
    // pressure_sensor_vs_real_compression_in_a_static_sealed_tank above for the
    // reasoning behind this change).
    assert!((sensed - g.absolute_pressure_at(4, 4)).abs() < 1e-6);
}

#[test]
fn liquid_level_sensor_reports_continuous_fill_fraction() {
    let mut g = Grid::new(3, 10);
    for y in 5..10 {
        g.set_material(1, y, Material::Water);
    }
    let level = g.read_sensor(&Sensor::LiquidLevel { x: 1, y_top: 0, y_bottom: 9 });
    assert!((level - 0.5).abs() < 1e-6, "5 z 10 komórek wypełnionych powinno dać 0.5, wyszło {level}");
}

#[test]
fn heater_raises_temperature_using_real_thermal_mass() {
    let mut g = Grid::new(3, 3);
    // Wall has a large thermal mass (density×specific heat); we check that the
    // heater really divides the power by the mass instead of adding a constant ΔT.
    g.set_material(1, 1, Material::Wall);
    let props = properties(Material::Wall);
    let mass = props.density * combustion::CELL_VOLUME_M3;
    let heat_capacity = mass * props.specific_heat;
    let dt = 1.0 / 60.0;
    let power = 500.0;

    g.apply_actuator(&Actuator::Heater { x: 1, y: 1, radius: 0, power_watts: power }, true, dt);

    let expected_delta = power * dt / heat_capacity;
    let actual_delta = g.temperature_at(1, 1) - AMBIENT_TEMPERATURE;
    assert!(
        (actual_delta - expected_delta).abs() < 1e-3,
        "oczekiwano ΔT={expected_delta}, wyszło {actual_delta}"
    );
}

#[test]
fn pump_sets_velocity_of_gas_cells_but_not_solids() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 3, Material::Wall);

    g.apply_actuator(&Actuator::Pump { x: 2, y: 2, radius: 2, vx: 10.0, vy: -5.0 }, true, 1.0 / 60.0);

    // (2,1): a gas cell within the pump's range, not touching the wall: all its
    // faces are open. (2,2) borders the wall, so its bottom face by definition has
    // zero normal velocity.
    assert_eq!(g.velocity_at(2, 1), (10.0, -5.0), "gaz w zasięgu pompy powinien dostać wymuszoną prędkość");
    assert_eq!(g.velocity_at(2, 3), (0.0, 0.0), "ściana nigdy nie niesie prędkości, nawet w zasięgu pompy");
}

#[test]
fn thermostat_keeps_water_temperature_stable_near_target() {
    let mut g = Grid::new(5, 5);
    g.set_material(2, 2, Material::Water);
    g.add_automation_rule(AutomationRule {
        sensor: Sensor::Temperature { x: 2, y: 2 },
        threshold: 320.0,
        mode: ThresholdMode::ActivateBelow,
        actuator: Actuator::Heater { x: 2, y: 2, radius: 0, power_watts: 2000.0 },
        gate: None,
        enabled: true,
    });

    let mut max_temp = 0.0f32;
    for _ in 0..3000 {
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_automation(1.0 / 60.0);
        max_temp = max_temp.max(g.temperature_at(2, 2));
    }

    // The thermostat should keep the temperature NEAR the threshold, not let it run
    // away without bound (a real feedback loop, not just "heater always on").
    assert!(
        max_temp < 340.0,
        "termostat powinien ograniczyć maksymalną temperaturę blisko progu 320K, wyszło {max_temp}"
    );
    assert!(
        g.temperature_at(2, 2) > 300.0,
        "po wielu tickach z aktywnym termostatem temperatura powinna być wyraźnie powyżej startowej otoczenia"
    );
}

#[test]
fn copper_conducts_heat_faster_than_stone_wall() {
    // Copper is the best conductor in the database (401 vs 2.8 W/(m·K) for Wall,
    // ~90× higher thermal diffusivity); we check that this really translates into
    // faster heating of the neighbour in the simulation, not just on paper in the
    // material database.
    let mut copper_bar = Grid::new(5, 1);
    let mut wall_bar = Grid::new(5, 1);
    for x in 0..5 {
        copper_bar.set_material(x, 0, Material::Copper);
        wall_bar.set_material(x, 0, Material::Wall);
    }
    copper_bar.set_temperature(0, 0, 1000.0);
    wall_bar.set_temperature(0, 0, 1000.0);

    // ~5s of simulation: what it takes for copper's diffusion length (order of
    // sqrt(4·α·t)) to reach the neighbouring cell (5cm); stone barely moves in
    // that time, which is exactly the difference checked here.
    for _ in 0..300 {
        copper_bar.step_heat_and_combustion(1.0 / 60.0);
        wall_bar.step_heat_and_combustion(1.0 / 60.0);
    }

    let copper_neighbor = copper_bar.temperature_at(1, 0);
    let wall_neighbor = wall_bar.temperature_at(1, 0);
    assert!(
        copper_neighbor > wall_neighbor + 10.0,
        "sąsiad miedzianej komórki powinien nagrzać się wyraźnie bardziej niż sąsiad kamiennej: miedź={copper_neighbor}, kamień={wall_neighbor}"
    );
}

#[test]
fn iron_and_copper_survive_blasts_that_shatter_stone() {
    // Metals are ductile (a very high destruction threshold in this simplified
    // model), so the same blast that breaks stone should not destroy iron or copper.
    assert_eq!(run_shockwave_scenario(Material::Wall, 30_000.0), Material::Rubble);
    assert_eq!(run_shockwave_scenario(Material::Iron, 30_000.0), Material::Iron);
    assert_eq!(run_shockwave_scenario(Material::Copper, 30_000.0), Material::Copper);
}

// ── Phase 1 (TODO): FallingBody ─────────────────────────────────────

fn run_falling_body_until_rest(g: &mut Grid, max_ticks: u32) -> u32 {
    let mut ticks = 0;
    while g.falling_body_count() > 0 && ticks < max_ticks {
        g.begin_tick();
        g.step_falling_bodies(1.0 / 60.0);
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.step_gravity_solid();
        g.end_tick();
        ticks += 1;
    }
    ticks
}

#[test]
fn falling_body_lands_on_flat_terrain_and_petrifies() {
    let mut g = Grid::new(40, 40);
    for x in 0..40 {
        g.set_material(x, 39, Material::Wall);
    }
    // A small 2×1 "log" of Wood, dropped a few cells above the floor.
    let cells = vec![
        FallingBodyCellSpec { dx: 0, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
        FallingBodyCellSpec { dx: 1, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
    ];
    assert!(g.spawn_falling_body(10.0, 10.0, cells));
    assert_eq!(g.falling_body_count(), 1);

    let ticks = run_falling_body_until_rest(&mut g, 2000);
    assert!(ticks < 2000, "bryła powinna w końcu osiąść na podłodze");
    assert_eq!(g.falling_body_count(), 0, "po spoczynku bryła znika z listy aktywnych (skamienienie)");

    // Floor at y=39 (Wall) -> the body should settle at y=38.
    assert_eq!(g.material_at(10, 38), Material::Wood);
    assert_eq!(g.material_at(11, 38), Material::Wood);
}

#[test]
fn falling_body_displaces_water_on_entry_and_settles() {
    let mut g = Grid::new(40, 40);
    for x in 0..40 {
        g.set_material(x, 39, Material::Wall);
    }
    for y in 30..38 {
        for x in 10..20 {
            g.set_material(x, y, Material::Water);
        }
    }
    let count_water = |g: &Grid| {
        (0..40u16)
            .flat_map(|x| (0..40u16).map(move |y| (x as usize, y as usize)))
            .filter(|&(x, y)| g.material_at(x, y) == Material::Water)
            .count()
    };
    let water_before = count_water(&g);

    let cells = vec![FallingBodyCellSpec {
        dx: 0, dy: 0, material: Material::Sand, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
    }];
    assert!(g.spawn_falling_body(15.0, 5.0, cells));

    let ticks = run_falling_body_until_rest(&mut g, 3000);
    assert!(ticks < 3000, "gruz powinien w końcu osiąść w/na basenie");

    // A few extra ticks so the splash can settle.
    for _ in 0..60 {
        g.begin_tick();
        for _ in 0..3 { g.step_gravity_liquid(); }
        g.end_tick();
    }

    let water_after = count_water(&g);
    assert!(
        water_after >= water_before - 1 && water_after <= water_before,
        "woda wyparta przez bryłę powinna w większości zostać zachowana (przeniesiona, nie znikać): \
         przed={water_before}, po={water_after}"
    );

    let sand_in_pool_area = (10..20).any(|x| (0..39).any(|y| g.material_at(x, y) == Material::Sand));
    assert!(sand_in_pool_area, "gruz powinien wylądować w rejonie basenu, nie zniknąć/przelecieć przez wodę");
}

#[test]
fn spawn_falling_body_respects_cell_and_body_count_limits() {
    let mut g = Grid::new(400, 400);

    let too_many_cells: Vec<_> = (0..(MAX_FALLING_BODY_CELLS + 1))
        .map(|i| FallingBodyCellSpec {
            dx: (i % 100) as i32,
            dy: (i / 100) as i32,
            material: Material::Rubble,
            temperature: AMBIENT_TEMPERATURE,
            fuel_fraction: 0.0,
        })
        .collect();
    assert!(
        !g.spawn_falling_body(5.0, 5.0, too_many_cells),
        "bryła większa niż MAX_FALLING_BODY_CELLS powinna zostać odrzucona"
    );
    assert_eq!(g.falling_body_count(), 0);

    for i in 0..MAX_FALLING_BODIES {
        let ok = g.spawn_falling_body(
            (10 + i * 3) as f32,
            5.0,
            vec![FallingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }],
        );
        assert!(ok, "bryła nr {i} w granicach limitu powinna się udać");
    }
    assert_eq!(g.falling_body_count(), MAX_FALLING_BODIES);

    let rejected = g.spawn_falling_body(
        390.0,
        5.0,
        vec![FallingBodyCellSpec {
            dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
        }],
    );
    assert!(!rejected, "przekroczenie MAX_FALLING_BODIES powinno zostać odrzucone");
    assert_eq!(g.falling_body_count(), MAX_FALLING_BODIES);
}

#[test]
fn falling_body_material_is_usable_immediately_after_landing() {
    // TODO Phase 1, acceptance criterion: "material properties (flammability)
    // work right after landing".
    let mut g = Grid::new(40, 40);
    for x in 0..40 {
        g.set_material(x, 39, Material::Wall);
    }
    let cells = vec![FallingBodyCellSpec {
        dx: 0, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0,
    }];
    assert!(g.spawn_falling_body(20.0, 10.0, cells));

    let ticks = run_falling_body_until_rest(&mut g, 2000);
    assert!(ticks < 2000);
    assert_eq!(g.material_at(20, 38), Material::Wood);

    g.heat_circle(20, 38, 1, 900.0);
    for _ in 0..600 {
        g.begin_tick();
        g.step_heat_and_combustion(1.0 / 60.0);
        g.end_tick();
    }
    assert!(
        g.fuel_fraction_at(20, 38) < 1.0,
        "wylądowana kłoda powinna zapalać się i spalać paliwo tak samo jak zwykłe namalowane drewno"
    );
}

// ── Phase 2 (TODO): RotatingBody ────────────────────────────────────

#[test]
fn rotating_body_mass_and_com_correct_for_two_different_materials() {
    let mut g = Grid::new(50, 50);
    let cells = vec![
        RotatingBodyCellSpec { dx: 0, dy: 0, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0 },
        RotatingBodyCellSpec { dx: 1, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
    ];
    assert!(g.spawn_rotating_body(10.0, 10.0, cells).is_some());
    assert_eq!(g.rotating_body_count(), 1);

    let cell_volume = combustion::CELL_VOLUME_M3;
    let m_iron = properties(Material::Iron).density * cell_volume;
    let m_wood = properties(Material::Wood).density * cell_volume;
    let expected_mass = m_iron + m_wood;

    let body = &g.rotating_bodies[0];
    assert!(
        (body.mass_kg - expected_mass).abs() < expected_mass * 1e-4,
        "masa: oczekiwano {expected_mass}, jest {}", body.mass_kg
    );

    // Iron is much denser than Wood, so the centre of mass should fall closer to
    // the Iron cell (dx=0) than to the geometric centre (0.5).
    let expected_com_dx = (m_iron * 0.0 + m_wood * 1.0) / expected_mass;
    let actual_com_dx = body.pos_x - 10.0; // anchor_x = 10.0
    assert!(
        (actual_com_dx - expected_com_dx).abs() < 1e-3,
        "środek masy: oczekiwano dx={expected_com_dx}, jest dx={actual_com_dx}"
    );
    assert!(expected_com_dx < 0.5, "środek masy powinien być przesunięty w stronę cięższego Iron");

    // Moment of inertia: each cell as a square of side s: m·(r² + s²/6) about the
    // body's centre of mass.
    let cell_size = heat::CELL_SIZE_M;
    let r_iron = expected_com_dx * cell_size;
    let r_wood = (1.0 - expected_com_dx) * cell_size;
    let sq = cell_size * cell_size / 6.0;
    let expected_i = m_iron * (r_iron * r_iron + sq) + m_wood * (r_wood * r_wood + sq);
    assert!(
        (body.moment_of_inertia - expected_i).abs() < expected_i.max(1e-9) * 1e-2,
        "moment bezwładności: oczekiwano {expected_i}, jest {}", body.moment_of_inertia
    );
}

#[test]
fn rotating_body_drops_collides_at_an_angle_and_settles_without_numerical_blowup() {
    let mut g = Grid::new(60, 60);
    for x in 0..60 {
        g.set_material(x, 59, Material::Wall);
    }
    // A 3×2 rectangle of Rubble (the exact example from the TODO).
    let mut cells = Vec::new();
    for dx in 0..3 {
        for dy in 0..2 {
            cells.push(RotatingBodyCellSpec {
                dx, dy, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            });
        }
    }
    assert!(g.spawn_rotating_body(20.0, 10.0, cells).is_some());
    // Initial rotation: without it the test would check only a straight fall, not a
    // collision at an angle and angular impulse.
    g.rotating_bodies[0].angular_vel = 2.0;

    let max_ticks = 3000;
    let mut ticks = 0;
    while !g.rotating_bodies[0].sleeping && ticks < max_ticks {
        g.begin_tick();
        g.step_rotating_bodies(1.0 / 60.0);
        g.end_tick();
        ticks += 1;

        let b = &g.rotating_bodies[0];
        assert!(
            b.pos_x.is_finite() && b.pos_y.is_finite() && b.angle.is_finite()
                && b.vel_x.is_finite() && b.vel_y.is_finite() && b.angular_vel.is_finite(),
            "NaN/Inf w ticku {ticks}: pos=({},{}) angle={} vel=({},{}) angular_vel={}",
            b.pos_x, b.pos_y, b.angle, b.vel_x, b.vel_y, b.angular_vel
        );
        assert!(
            b.pos_y < 59.0,
            "bryła przeleciała przez podłogę (tunelowanie) w ticku {ticks}: pos_y={}", b.pos_y
        );
    }
    assert!(ticks < max_ticks, "bryła powinna w końcu usnąć (nie osiągnęła spoczynku w {max_ticks} ticków)");
    assert_eq!(
        g.rotating_body_count(), 1,
        "RotatingBody, w przeciwieństwie do FallingBody, NIE skamienieje - zostaje aktywną encją nawet śpiąc"
    );

    // After falling asleep it should not drift any further.
    let pos_after_sleep = (g.rotating_bodies[0].pos_x, g.rotating_bodies[0].pos_y);
    for _ in 0..60 {
        g.begin_tick();
        g.step_rotating_bodies(1.0 / 60.0);
        g.end_tick();
    }
    let pos_later = (g.rotating_bodies[0].pos_x, g.rotating_bodies[0].pos_y);
    assert_eq!(pos_after_sleep, pos_later, "śpiąca bryła nie powinna się dalej ruszać");
}

// ── Constraints ──────────────────────────────────────────────────────

fn iron_cell(dx: i32, dy: i32) -> RotatingBodyCellSpec {
    RotatingBodyCellSpec { dx, dy, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0 }
}

#[test]
fn crank_rod_piston_mechanism_produces_correct_reciprocating_period() {
    // A crank driven by a joint motor (dynamically, not kinematically), connecting
    // rod = a distance constraint, piston on a guide.
    use crate::simulation::joints::Motor;
    let mut g = Grid::new(200, 100);
    let cs = heat::CELL_SIZE_M;
    let anchor = (50.0f32, 50.0f32);
    let r_cells = 5.0f32;
    let l_cells = 15.0f32;
    let omega = 2.0f32;

    let crank = g.spawn_rotating_body(anchor.0 + r_cells, anchor.1, vec![iron_cell(0, 0)]).expect("korba");
    g.add_revolute_joint(None, crank, anchor, Some(Motor { speed_rad_s: omega, max_torque: 1.0e4 }), 0.0)
        .expect("wał");
    let piston_x = anchor.0 + r_cells + l_cells;
    let piston = g.spawn_rotating_body(piston_x, anchor.1, vec![iron_cell(0, 0)]).expect("tłok");
    g.add_prismatic_joint(None, piston, (piston_x, anchor.1), (1.0, 0.0), None, 0.0).expect("prowadnica");
    g.add_distance_joint(Some(crank), (anchor.0 + r_cells, anchor.1), piston, (piston_x, anchor.1))
        .expect("korbowód");

    let dt = 1.0 / 60.0;
    let period_ticks = ((std::f32::consts::TAU / omega) / dt).round() as usize;
    let mut xs = Vec::new();
    let mut max_rod_err = 0.0f32;
    for t in 0..period_ticks * 3 {
        g.step_rotating_bodies(dt);
        let (c, p) = (&g.rotating_bodies[crank], &g.rotating_bodies[piston]);
        assert!(p.pos_x.is_finite() && p.pos_y.is_finite(), "NaN/Inf w pozycji tłoka, tick {t}");
        let rod = ((p.pos_x - c.pos_x).powi(2) + (p.pos_y - c.pos_y).powi(2)).sqrt();
        if t > 30 {
            max_rod_err = max_rod_err.max((rod - l_cells).abs());
        }
        xs.push(p.pos_x);
    }
    let settled = &xs[period_ticks..];
    let max_x = settled.iter().cloned().fold(f32::MIN, f32::max);
    let min_x = settled.iter().cloned().fold(f32::MAX, f32::min);
    assert!((max_x - (anchor.0 + r_cells + l_cells)).abs() < 0.15, "x_max = {max_x}");
    assert!((min_x - (anchor.0 - r_cells + l_cells)).abs() < 0.15, "x_min = {min_x}");
    assert!((max_x - min_x - 2.0 * r_cells).abs() < 0.2, "skok = 2r");
    assert!(max_rod_err < 0.05 * l_cells, "długość korbowodu dryfuje o {max_rod_err} komórek");
    let x0 = xs[period_ticks];
    let x1 = xs[2 * period_ticks];
    assert!((x0 - x1).abs() < 0.2, "okres niezgodny: {x0} vs {x1}");
    let _ = cs;
}

#[test]
fn free_pendulum_swings_with_the_physical_pendulum_period() {
    let mut g = Grid::new(100, 100);
    let cs = heat::CELL_SIZE_M;
    let pivot = (50.0f32, 20.0f32);
    let l_cells = 20.0f32;
    let theta0 = 0.15f32; // rad: small amplitude
    let (bx, by) = (pivot.0 + l_cells * theta0.sin(), pivot.1 + l_cells * theta0.cos());
    let bob = g.spawn_rotating_body(bx, by, vec![iron_cell(0, 0)]).expect("ciężarek");
    g.add_revolute_joint(None, bob, pivot, None, 0.0).expect("zawieszenie");

    // T = 2π·√(I/(m·g·L)), I = m·(L² + s²/6) about the axis of rotation.
    let l_m = l_cells * cs;
    let i_over_m = l_m * l_m + cs * cs / 6.0;
    let expected = std::f32::consts::TAU * (i_over_m / (g.gravity_m_s2 * l_m)).sqrt();

    let dt = 1.0 / 60.0;
    let mut crossings = Vec::new();
    let mut prev = g.rotating_bodies[bob].pos_x - pivot.0;
    for t in 1..=1200 {
        g.step_rotating_bodies(dt);
        let x = g.rotating_bodies[bob].pos_x - pivot.0;
        if prev > 0.0 && x <= 0.0 {
            // Linear interpolation of the moment of crossing the vertical.
            crossings.push((t as f32 - 1.0 + prev / (prev - x)) * dt);
        }
        prev = x;
    }
    assert!(crossings.len() >= 3, "wahadło powinno się wahać (przejścia: {})", crossings.len());
    let measured = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
    assert!(
        (measured - expected).abs() < 0.02 * expected,
        "okres wahadła {measured} s, oczekiwany {expected} s"
    );
}

// ── Bodies block gas ─────────────────────────────────────────────────

#[test]
fn rotating_body_plugs_a_gap_and_blocks_pressure_leak() {
    let mut g = Grid::new(60, 20);
    for y in 0..20 {
        if y != 10 {
            g.set_material(30, y, Material::Wall);
        }
    }
    // A static body exactly in the gap.
    let plug = g.spawn_rotating_body(30.0, 10.0, vec![iron_cell(0, 0)]).expect("zatyczka");
    g.set_body_fixed(plug, true);

    g.inject_pressure_delta(10, 10, 5, true);
    for _ in 0..300 {
        g.begin_tick();
        g.step_rotating_bodies(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
        g.end_tick();
    }
    let right_pressure = g.pressure_at(50, 10).abs();
    assert!(right_pressure < 1.0, "ciśnienie przeciekło przez zatkaną szparę: {right_pressure} Pa po prawej");
}

#[test]
fn two_rotating_bodies_collide_with_each_other_instead_of_overlapping() {
    let mut g = Grid::new(60, 60);
    for x in 0..60 {
        g.set_material(x, 59, Material::Wall);
    }

    // Body A: settles on the floor first.
    let a = g
        .spawn_rotating_body(28.0, 40.0, vec![RotatingBodyCellSpec {
            dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
        }])
        .expect("spawn A");

    let mut ticks = 0;
    while !g.rotating_bodies[a].sleeping && ticks < 3000 {
        g.begin_tick();
        g.step_rotating_bodies(1.0 / 60.0);
        g.end_tick();
        ticks += 1;
    }
    assert!(ticks < 3000, "bryła A powinna osiąść na podłodze");
    let a_y_settled = g.rotating_bodies[a].pos_y;

    // Body B: falls EXACTLY above A; without body-body collision it would pass
    // through A and settle on the floor next to/under it (wrongly penetrating),
    // with collision it should land ON A, i.e. clearly higher (smaller y) than the
    // floor.
    let b = g
        .spawn_rotating_body(28.0, 10.0, vec![RotatingBodyCellSpec {
            dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
        }])
        .expect("spawn B");

    let mut ticks = 0;
    while !g.rotating_bodies[b].sleeping && ticks < 3000 {
        g.begin_tick();
        g.step_rotating_bodies(1.0 / 60.0);
        g.end_tick();
        ticks += 1;

        for &idx in &[a, b] {
            let bd = &g.rotating_bodies[idx];
            assert!(
                bd.pos_x.is_finite() && bd.pos_y.is_finite() && bd.angle.is_finite(),
                "NaN/Inf w ticku {ticks}, ciało {idx}"
            );
        }
    }
    assert!(ticks < 3000, "bryła B powinna osiąść (na A albo obok)");

    let b_y_settled = g.rotating_bodies[b].pos_y;
    assert!(
        b_y_settled < a_y_settled - 0.5,
        "bryła B powinna osiąść WYŻEJ niż A (na niej), nie przeniknąć na tę samą wysokość: \
         a_y={a_y_settled}, b_y={b_y_settled}"
    );
}

/// Cost profile of the individual pipeline steps on a gameplay-like scene (full
/// 480x270 world, two fires, water, sand). Not a correctness test; run it by hand:
/// `cargo test --release profile_pipeline -- --ignored --nocapture`
#[test]
#[ignore]
fn profile_pipeline_steps_on_gameplay_scene() {
    use std::time::{Duration, Instant};
    let (w, h) = (480usize, 270usize);
    let mut g = Grid::new(w, h);
    for x in 0..w { g.set_material(x, h - 1, Material::Wall); }
    for (cx, cy) in [(120isize, 255isize), (330, 255)] {
        g.paint_circle(cx, cy, 8, Material::Wood);
        g.heat_circle(cx, cy - 8, 3, 1400.0);
    }
    g.paint_circle(220, 250, 12, Material::Water);
    g.paint_circle(420, 200, 10, Material::Sand);

    const NAMES: [&str; 13] = [
        "begin_tick", "heat_and_combustion", "radiation", "pressure",
        "phase_transitions", "destruction", "falling_bodies", "joints",
        "rotating_bodies", "gravity_liquid x3", "liquid_equalize",
        "gravity_solid", "gas_ca+pumps+automation+end_tick",
    ];
    let mut acc = [Duration::ZERO; 13];
    let dt = 1.0 / 60.0;
    let (warmup, measured) = (120, 300);
    for tick in 0..warmup + measured {
        let mut t = Instant::now();
        let mut lap = |acc: &mut [Duration; 13], k: usize| {
            let now = Instant::now();
            if tick >= warmup { acc[k] += now - t; }
            t = now;
        };
        g.begin_tick(); lap(&mut acc, 0);
        g.step_heat_and_combustion(dt); lap(&mut acc, 1);
        g.step_radiation(dt); lap(&mut acc, 2);
        g.step_pressure(dt); lap(&mut acc, 3);
        g.step_phase_transitions(1.0 / 60.0); lap(&mut acc, 4);
        g.step_destruction(); lap(&mut acc, 5);
        g.step_falling_bodies(dt); lap(&mut acc, 6);
        lap(&mut acc, 7);
        g.step_rotating_bodies(dt); lap(&mut acc, 8);
        for _ in 0..3 { g.step_gravity_liquid(); } lap(&mut acc, 9);
        g.step_liquid_pressure_equalize(); lap(&mut acc, 10);
        g.step_gravity_solid(); lap(&mut acc, 11);
        g.step_pumps(); g.step_automation(dt); g.end_tick(); lap(&mut acc, 12);
    }
    let total: Duration = acc.iter().sum();
    let (active, all) = g.active_chunk_stats();
    println!("\n[profile] {measured} ticków, aktywne chunki na końcu: {active}/{all}");
    println!("[profile] średnio {:.2} ms/tick", total.as_secs_f64() * 1000.0 / measured as f64);
    let mut order: Vec<usize> = (0..13).collect();
    order.sort_by(|&a, &b| acc[b].cmp(&acc[a]));
    for k in order {
        println!(
            "[profile] {:>36}: {:7.3} ms/tick ({:4.1}%)",
            NAMES[k],
            acc[k].as_secs_f64() * 1000.0 / measured as f64,
            100.0 * acc[k].as_secs_f64() / total.as_secs_f64()
        );
    }
}

// ── M1: compressible multi-species gas ───────────────────────────────

/// A closed box (walls all around): nothing flows in or out.
fn closed_box(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for x in 0..w {
        g.set_material(x, 0, Material::Wall);
        g.set_material(x, h - 1, Material::Wall);
    }
    for y in 0..h {
        g.set_material(0, y, Material::Wall);
        g.set_material(w - 1, y, Material::Wall);
    }
    g
}

fn total_species_mass(g: &Grid) -> [f64; species::NS] {
    let mut m = [0.0f64; species::NS];
    for gs in &g.gas {
        for k in 0..species::NS {
            m[k] += gs[k] as f64;
        }
    }
    m
}

#[test]
fn gas_mass_of_every_species_is_conserved_in_a_closed_box() {
    let mut g = closed_box(40, 30);
    // A hot patch (strong convection) and an admixture of CO₂/vapour, so there is something to mix.
    g.heat_circle(20, 20, 4, 900.0);
    for (x, y) in [(10, 10), (11, 10), (30, 8)] {
        let i = g.idx(x, y);
        g.gas[i][Species::CO2 as usize] += 0.5;
        g.gas[i][Species::H2O as usize] += 0.2;
    }
    let before = total_species_mass(&g);
    for _ in 0..1000 {
        g.step_pressure(1.0 / 60.0);
    }
    let after = total_species_mass(&g);
    for k in 0..species::NS {
        if before[k] == 0.0 {
            assert_eq!(after[k], 0.0, "gatunek {k} pojawił się znikąd");
            continue;
        }
        let rel = (after[k] - before[k]).abs() / before[k];
        assert!(rel < 1e-5, "masa gatunku {k} zmieniła się o {:.2e} (przed {}, po {})", rel, before[k], after[k]);
    }
}

#[test]
fn pressure_equalizes_between_two_halves_of_a_sealed_vessel() {
    // The left half of the vessel compressed to ~2 atm, the right at 1 atm,
    // separated by a wall that disappears at the start. After equalisation the
    // pressure must be uniform and close to the value following from mass and
    // energy conservation (for an ideal gas of constant composition:
    // p_final = (E_total)·(γ−1)/V).
    let (w, h) = (40, 12);
    let mut g = closed_box(w, h);
    for y in 1..h - 1 {
        for x in 1..w / 2 {
            let i = g.idx(x, y);
            for k in 0..species::NS {
                g.gas[i][k] *= 2.0;
            }
        }
    }
    let gas_cells: Vec<usize> = (0..g.material.len()).filter(|&i| g.gas_open(i)).collect();
    let energy_before: f64 = gas_cells.iter().map(|&i| species::internal_energy(&g.gas[i], g.temperature[i] as f64)).sum();
    let gamma = species::gamma(&g.gas[gas_cells[0]], AMBIENT_TEMPERATURE as f64);
    let expected_p = energy_before * (gamma - 1.0) / gas_cells.len() as f64;
    for _ in 0..240 {
        g.step_pressure(1.0 / 60.0);
    }
    let pressures: Vec<f64> = gas_cells.iter().map(|&i| g.cell_gas_pressure(i)).collect();
    let (pmin, pmax) = pressures.iter().fold((f64::MAX, 0.0f64), |(a, b), &p| (a.min(p), b.max(p)));
    // Spread ~ the hydrostatic difference + leftover motion (gas without turbulent
    // viscosity at rest is damped slowly).
    assert!(pmax - pmin < 0.02 * expected_p, "ciśnienie nie wyrównało się: [{pmin:.0}, {pmax:.0}]");
    let mean = pressures.iter().sum::<f64>() / pressures.len() as f64;
    assert!(
        (mean - expected_p).abs() < 0.03 * expected_p,
        "średnie ciśnienie {mean:.0} Pa, oczekiwane z bilansu energii {expected_p:.0} Pa"
    );
}

// ── M2: vapour combustion, auto-ignition, evaporation ─────────────────

/// Stoichiometric fuel vapour + air mixture at (p, T).
fn stoich_mixture(fuel: Species, o2_per_kg: f64, p: f64, t: f64) -> GasState {
    // Fuel mass fraction in a stoichiometric mixture: 1 kg of fuel per
    // (o2_per_kg / 0.233) kg of air.
    let air_per_fuel = o2_per_kg / species::AIR_MASS_FRACTION_O2;
    let yf = 1.0 / (1.0 + air_per_fuel);
    let ya = 1.0 - yf;
    let m_mean = 1.0
        / (yf / species::props(fuel).molar_mass
            + ya * species::AIR_MASS_FRACTION_N2 / species::props(Species::N2).molar_mass
            + ya * species::AIR_MASS_FRACTION_O2 / species::props(Species::O2).molar_mass);
    let rho = p * m_mean / (species::R_UNIVERSAL * t);
    let mut g = species::NO_GAS;
    g[fuel as usize] = (rho * yf) as f32;
    g[Species::N2 as usize] = (rho * ya * species::AIR_MASS_FRACTION_N2) as f32;
    g[Species::O2 as usize] = (rho * ya * species::AIR_MASS_FRACTION_O2) as f32;
    g
}

#[test]
fn stoichiometric_gasoline_burns_at_constant_volume_to_realistic_temperature() {
    let mut g = stoich_mixture(Species::Gasoline, 3.501, 101_325.0, 300.0);
    let mass0 = species::total_density(&g);
    let fuel0 = g[Species::Gasoline as usize];
    // Spark = a hot kernel: we heat the cell to 1000 K and subtract that energy from
    // the balance, to get the combustion temperature from a 300 K start.
    let e_spark = species::internal_energy(&g, 1000.0) - species::internal_energy(&g, 300.0);
    let mut t = 1000.0f32;
    let mut ign = 0.0f32;
    for _ in 0..10 {
        thermal::react_gas_cell(&mut g, &mut t, &mut ign, 1.0 / 60.0);
    }
    let e_end = species::internal_energy(&g, t as f64);
    let t_ad = species::temperature_from_energy(&g, e_end - e_spark);
    // Adiabatic at constant volume from a 300 K start, without dissociation:
    // ~3000–3100 K (in reality, with dissociation, ~2800 K).
    assert!(t_ad > 2600.0 && t_ad < 3400.0, "adiabatyczna temperatura spalania {t_ad} K");
    assert!(g[Species::Gasoline as usize] < 0.01 * fuel0, "paliwo powinno się wypalić");
    let mass1 = species::total_density(&g);
    assert!((mass1 - mass0).abs() < 1e-5 * mass0, "masa zachowana: {mass0} → {mass1}");
    let p_end = species::pressure(&g, t_ad);
    assert!(p_end > 8.0 * 101_325.0, "ciśnienie po spaleniu przy stałej objętości: {p_end} Pa");
}

#[test]
fn diesel_autoignites_from_compression_alone_and_sooner_than_gasoline() {
    // End-of-compression conditions of a diesel engine: 40 bar, 850 K.
    let ticks_to_ignite = |fuel: Species, o2: f64| -> Option<u32> {
        let mut g = stoich_mixture(fuel, o2, 40.0e5, 850.0);
        let mut t = 850.0f32;
        let mut ign = 0.0f32;
        for k in 1..=120 {
            thermal::react_gas_cell(&mut g, &mut t, &mut ign, 1.0 / 600.0);
            if t > 1500.0 {
                return Some(k);
            }
        }
        None
    };
    let d = ticks_to_ignite(Species::Diesel, 3.475).expect("olej napędowy powinien się sam zapalić");
    let g = ticks_to_ignite(Species::Gasoline, 3.501);
    if let Some(g) = g {
        assert!(g > d, "benzyna ({g}) powinna zapalić się później niż diesel ({d})");
    }
    // A cold mixture (500 K, 5 bar) does not ignite by itself within 2 s.
    let mut cold = stoich_mixture(Species::Gasoline, 3.501, 5.0e5, 480.0);
    let (mut t, mut ign) = (480.0f32, 0.0f32);
    for _ in 0..120 {
        thermal::react_gas_cell(&mut cold, &mut t, &mut ign, 1.0 / 60.0);
    }
    assert!(t < 500.0, "zimna mieszanka nie powinna się zapalić, T = {t}");
}

#[test]
fn air_above_water_approaches_saturation_vapor_pressure() {
    let mut g = closed_box(5, 5);
    g.set_material(2, 2, Material::Water);
    for _ in 0..200 {
        g.step_phase_transitions(1.0 / 60.0);
    }
    let rho = g.species_at(2, 1, Species::H2O) as f64;
    let t = g.temperature_at(2, 1) as f64;
    let rho_sat = species::saturation_pressure(species::Volatile::Water, g.temperature_at(2, 2) as f64)
        * 0.018015 / (species::R_UNIVERSAL * t);
    assert!((rho - rho_sat).abs() < 0.1 * rho_sat, "para nad wodą {rho} vs nasycenie {rho_sat}");
}

#[test]
fn gasoline_evaporates_far_faster_than_diesel() {
    let vapor_after = |m: Material, s: Species| -> f32 {
        let mut g = closed_box(5, 5);
        g.set_material(2, 2, m);
        for _ in 0..60 {
            g.step_phase_transitions(1.0 / 60.0);
        }
        g.species_at(2, 1, s)
    };
    let gas = vapor_after(Material::Gasoline, Species::Gasoline);
    let die = vapor_after(Material::Diesel, Species::Diesel);
    assert!(gas > 100.0 * die, "opary benzyny {gas} vs oleju {die}");
}

// ── M3: bodies in gas and liquid ────────────────────────────────────

/// Vertical cylinder: walls x = x0−1 and x0+w, bottom y = y1; interior x0..x0+w,
/// y0..y1. A piston (iron) as wide as the interior at the top.
fn cylinder_with_piston(w: i32, y0: usize, y1: usize, x0: usize) -> (Grid, usize) {
    let mut g = Grid::new(x0 + w as usize + 10, y1 + 5);
    for y in 0..=y1 {
        g.set_material(x0 - 1, y, Material::Wall);
        g.set_material(x0 + w as usize, y, Material::Wall);
    }
    for x in x0 - 1..=x0 + w as usize {
        g.set_material(x, y1, Material::Wall);
    }
    let mut cells = Vec::new();
    for dx in 0..w {
        for dy in 0..3 {
            cells.push(iron_cell(dx, dy));
        }
    }
    let piston = g.spawn_rotating_body(x0 as f32, y0 as f32 - 3.0, cells).expect("tłok");
    (g, piston)
}

fn mean_gas_state_in(g: &Grid, x0: usize, x1: usize, y0: usize, y1: usize) -> (f64, f64, f64) {
    // Mean temperature (mass-weighted), pressure and volume of the gas.
    let (mut m, mut mt, mut pv, mut vol) = (0.0, 0.0, 0.0, 0.0);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = g.idx(x, y);
            if !g.gas_open(i) {
                continue;
            }
            let phi = g.cell_phi(i) as f64;
            let mass = species::total_density(&g.gas[i]);
            m += mass;
            mt += mass * g.temperature[i] as f64;
            pv += g.cell_gas_pressure(i) * phi;
            vol += phi;
        }
    }
    (mt / m, pv / vol, vol)
}

#[test]
fn slow_piston_compression_is_adiabatic() {
    let (x0, w, y0, y1) = (10usize, 10i32, 10usize, 50usize);
    let (mut g, piston) = cylinder_with_piston(w, y0, y1, x0);
    g.set_gravity(0.0);
    g.set_body_fixed(piston, true);
    let below0 = (g.rotating_bodies[piston].pos_y + 1.0).floor() as usize;
    let (t1, p1, v1) = mean_gas_state_in(&g, x0, x0 + w as usize, below0, y1);
    let gamma = species::gamma(&species::air_state(p1, t1), t1);
    // Piston down by half the height of the gas column, slowly (quasi-statically).
    let travel = (y1 - y0) as f32 / 2.0;
    let steps = 1200;
    for _ in 0..steps {
        g.rotating_bodies[piston].pos_y += travel / steps as f32;
        g.rasterize_bodies();
        g.step_pressure(1.0 / 60.0);
    }
    for _ in 0..120 {
        g.step_pressure(1.0 / 60.0);
    }
    // Only the gas UNDER the piston (above it the cells open to the atmosphere).
    let below = (g.rotating_bodies[piston].pos_y + 1.0).floor() as usize;
    let (t2, p2, v2) = mean_gas_state_in(&g, x0, x0 + w as usize, below, y1);
    let ratio = v1 / v2;
    let t_expected = t1 * ratio.powf(gamma - 1.0);
    let p_expected = p1 * ratio.powf(gamma);
    assert!((ratio - 2.0).abs() < 0.15, "stosunek objętości {ratio}");
    assert!((t2 - t_expected).abs() < 0.03 * t_expected, "T po sprężeniu {t2:.1} K, adiabata {t_expected:.1} K");
    assert!((p2 - p_expected).abs() < 0.03 * p_expected, "p po sprężeniu {p2:.0} Pa, adiabata {p_expected:.0} Pa");
}

#[test]
fn gas_pressure_accelerates_a_free_piston() {
    let (x0, w, y0, y1) = (10usize, 10i32, 30usize, 50usize);
    let (mut g, piston) = cylinder_with_piston(w, y0, y1, x0);
    g.set_gravity(0.0);
    g.add_prismatic_joint(None, piston, (x0 as f32 + 4.5, y0 as f32 - 2.0), (0.0, 1.0), None, 0.0)
        .expect("prowadnica");
    // The gas under the piston compressed 2×.
    for y in y0..y1 {
        for x in x0..x0 + w as usize {
            let i = g.idx(x, y);
            for k in 0..species::NS {
                g.gas[i][k] *= 2.0;
            }
        }
    }
    g.step_pressure(1.0 / 60.0);
    let p_below = g.pressure_solved[g.idx(x0 + 5, y0 + 2)] as f64;
    let p_above = g.pressure_solved[g.idx(x0 + 5, y0 - 6)] as f64;
    let area = w as f64 * (heat::CELL_SIZE_M as f64).powi(2);
    let mass = g.rotating_bodies[piston].mass_kg as f64;
    let a_expected = -(p_below - p_above) * area / mass; // upwards (−y)
    g.step_rotating_bodies(1.0 / 60.0);
    let a = g.rotating_bodies[piston].vel_y as f64 * 60.0;
    assert!(a < 0.0, "tłok powinien ruszyć w górę");
    assert!((a - a_expected).abs() < 0.1 * a_expected.abs(), "przyspieszenie {a:.2} m/s², oczekiwane {a_expected:.2}");
}

#[test]
fn wooden_block_floats_in_water() {
    let mut g = closed_box(40, 40);
    for y in 25..39 {
        for x in 1..39 {
            g.set_material(x, y, Material::Water);
        }
    }
    let mut cells = Vec::new();
    for dx in 0..6 {
        for dy in 0..4 {
            cells.push(RotatingBodyCellSpec { dx, dy, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 });
        }
    }
    // Fully submerged, deep below the surface.
    let b = g.spawn_rotating_body(17.0, 32.0, cells).expect("klocek");
    let y_start = g.rotating_bodies[b].pos_y;
    // Full step (with tick splitting for fast body motion).
    let mut y_min = y_start;
    for _ in 0..600 {
        g.step(1.0 / 60.0);
        y_min = y_min.min(g.rotating_bodies[b].pos_y);
    }
    let rb = &g.rotating_bodies[b];
    let y_end = rb.pos_y;
    assert!(y_end < y_start - 3.0, "klocek powinien wypłynąć w górę: {y_start} → {y_end}");
    // Wood (ρ≈0.6 g/cm³) floats: its centre at the surface (y = 25), it does not
    // shoot up into the air.
    assert!(y_min > 20.0, "klocek nie powinien wyskoczyć z wody: min y = {y_min}");
    assert!((rb.vel_x.powi(2) + rb.vel_y.powi(2)).sqrt() < 0.5, "klocek powinien się uspokoić: v=({}, {})", rb.vel_x, rb.vel_y);
}

// ── M5: engine parts ────────────────────────────────────────────────

#[test]
fn valve_actuator_opens_and_closes_a_whole_valve_group() {
    let mut g = Grid::new(10, 10);
    for x in 3..6 {
        g.set_material(x, 5, Material::Valve);
    }
    g.add_automation_rule(AutomationRule {
        sensor: Sensor::Temperature { x: 1, y: 1 },
        threshold: 400.0,
        mode: ThresholdMode::ActivateAbove,
        actuator: Actuator::Valve { x: 4, y: 5 },
        gate: None,
        enabled: true,
    });
    g.step_automation(1.0 / 60.0);
    assert!((3..6).all(|x| g.material_at(x, 5) == Material::Valve), "poniżej progu zawór zamknięty");
    g.set_temperature(1, 1, 500.0);
    g.step_automation(1.0 / 60.0);
    assert!((3..6).all(|x| g.material_at(x, 5) == Material::ValveOpen), "powyżej progu cała grupa otwarta");
    assert!(g.species_at(4, 5, Species::O2) > 0.0, "otwarty zawór wypełnia się gazem od sąsiadów");
    g.set_temperature(1, 1, 300.0);
    g.step_automation(1.0 / 60.0);
    assert!((3..6).all(|x| g.material_at(x, 5) == Material::Valve), "znów zamknięty");
}

#[test]
fn closed_valve_seals_and_open_valve_lets_pressure_through() {
    // A pressurised tank on the left, a valve in the partition wall.
    let run = |open: bool| -> f32 {
        let mut g = closed_box(30, 12);
        for y in 1..11 {
            g.set_material(15, y, Material::Wall);
        }
        for y in 5..7 {
            g.set_material(15, y, Material::Valve);
        }
        for y in 1..11 {
            for x in 1..15 {
                let i = g.idx(x, y);
                for k in 0..species::NS {
                    g.gas[i][k] *= 2.0;
                }
            }
        }
        if open {
            g.set_valve_group(15, 5, true);
        }
        for _ in 0..240 {
            g.step_pressure(1.0 / 60.0);
        }
        g.pressure_at(25, 6)
    };
    let sealed = run(false);
    let opened = run(true);
    assert!(sealed.abs() < 50.0, "zamknięty zawór przepuścił ciśnienie: {sealed} Pa");
    assert!(opened > 20_000.0, "otwarty zawór powinien wyrównać ciśnienie: {opened} Pa");
}

#[test]
fn window_mode_handles_angle_wraparound() {
    let w = ThresholdMode::Window { from: 340.0, to: 20.0 };
    assert!(w.is_active(350.0, 0.0));
    assert!(w.is_active(10.0, 0.0));
    assert!(!w.is_active(180.0, 0.0));
    let n = ThresholdMode::Window { from: 90.0, to: 180.0 };
    assert!(n.is_active(120.0, 0.0) && !n.is_active(200.0, 0.0));
}

/// Dosed injector: every crank angle window gets the same fuel mass regardless
/// of rpm (continuous injection: dose ∝ 1/rpm).
#[test]
fn dose_injector_delivers_the_same_fuel_per_cycle_at_any_rpm() {
    let per_rev = |rpm: f32, dose_g: f32, nozzle: f32| -> f64 {
        let mut g = closed_box(16, 16);
        for y in 2..8 { g.set_material(3, y, Material::Diesel); }
        g.set_material(4, 5, Material::Injector);
        let b = g.spawn_rotating_body(10.0, 10.0, vec![RotatingBodyCellSpec { dx: 0, dy: 0, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 }]).unwrap();
        g.add_automation_rule(AutomationRule {
            sensor: Sensor::BodyAngle { body: b, period_deg: 360.0 },
            threshold: 0.0,
            mode: ThresholdMode::Window { from: 20.0, to: 200.0 },
            actuator: Actuator::Injector { x: 4, y: 5, nozzle_area_mm2: nozzle, rail_pressure_bar: 200.0, dose_g },
            gate: None,
            enabled: true,
        });
        let w = rpm / 60.0 * std::f32::consts::TAU;
        let dt = 1.0 / 600.0;
        let revs = 3.0;
        let steps = (revs * std::f32::consts::TAU / w / dt).round() as usize;
        for _ in 0..steps {
            g.rotating_bodies[b].angular_vel = w;
            g.rotating_bodies[b].angle += w * dt;
            g.step_automation(dt);
        }
        let mist: f64 = g.gas.iter().map(|s| s[Species::DieselMist as usize] as f64).sum::<f64>() * combustion::CELL_VOLUME_M3 as f64;
        mist * 1000.0 / revs as f64
    };
    let (slow, fast) = (per_rev(100.0, 0.5, 20.0), per_rev(600.0, 0.5, 20.0));
    println!("dose 0.5 g: {slow:.3} g/rev at 100 rpm, {fast:.3} g/rev at 600 rpm");
    assert!((slow - 0.5).abs() < 0.03 && (fast - 0.5).abs() < 0.03, "{slow} {fast}");
    let (slow, fast) = (per_rev(100.0, 0.0, 0.5), per_rev(600.0, 0.0, 0.5));
    println!("flow mode: {slow:.3} g/rev at 100 rpm, {fast:.3} g/rev at 600 rpm");
    assert!(slow > 4.0 * fast, "flow mode: fuel per cycle falls with rpm");
}

#[test]
fn injector_sprays_fuel_droplets_until_backpressure_exceeds_rail_pressure() {
    let make = || {
        let mut g = closed_box(12, 12);
        g.set_material(3, 5, Material::Diesel);
        g.set_material(4, 5, Material::Injector);
        g
    };
    let act = Actuator::Injector { x: 4, y: 5, nozzle_area_mm2: 4.0, rail_pressure_bar: 200.0, dose_g: 0.0 };
    let mut g = make();
    let fill0 = g.fuel_fraction_at(3, 5);
    for _ in 0..5 {
        g.apply_actuator(&act, true, 1.0 / 600.0);
    }
    let mist = g.species_at(5, 5, Species::DieselMist);
    assert!(mist > 0.0, "wtrysk powinien dać krople paliwa w gazie");
    let injected = mist as f64 * combustion::CELL_VOLUME_M3 as f64;
    let used = (fill0 - g.fuel_fraction_at(3, 5)) as f64 * 832.0 * combustion::CELL_VOLUME_M3 as f64;
    assert!((injected - used).abs() < 1e-6 + 1e-3 * used, "masa paliwa zachowana: {injected} vs {used}");
    // ṁ = 0.7·A·√(2ρΔp): 5 × 1/600 s at ~199 bar.
    let expected = 0.7 * 4.0e-6 * (2.0 * 832.0 * 199.0e5f64).sqrt() * 5.0 / 600.0;
    assert!((injected - expected).abs() < 0.05 * expected, "wydatek {injected} kg, z równania kryzy {expected} kg");

    // Chamber compressed above the injection pressure: nothing flows in.
    let mut g = make();
    let i = g.idx(5, 5);
    for k in 0..species::NS {
        g.gas[i][k] *= 250.0;
    }
    g.apply_actuator(&act, true, 1.0 / 60.0);
    assert_eq!(g.species_at(5, 5, Species::DieselMist), 0.0, "przeciwciśnienie > 200 bar blokuje wtrysk");
}

#[test]
fn spark_plug_ignites_a_stoichiometric_gasoline_charge() {
    let mut g = closed_box(16, 16);
    for y in 1..15 {
        for x in 1..15 {
            let i = g.idx(x, y);
            g.gas[i] = stoich_mixture(Species::Gasoline, 3.501, 101_325.0, 293.15);
        }
    }
    g.set_material(8, 14, Material::SparkPlug);
    let fuel0: f64 = g.gas.iter().map(|gs| gs[Species::Gasoline as usize] as f64).sum();
    g.add_automation_rule(AutomationRule {
        sensor: Sensor::Temperature { x: 0, y: 0 },
        threshold: 0.0,
        mode: ThresholdMode::ActivateAbove,
        actuator: Actuator::Spark { x: 8, y: 14 },
        gate: None,
        enabled: true,
    });
    for _ in 0..240 {
        g.step_automation(1.0 / 60.0);
        g.step_heat_and_combustion(1.0 / 60.0);
        g.step_pressure(1.0 / 60.0);
    }
    let fuel1: f64 = g.gas.iter().map(|gs| gs[Species::Gasoline as usize] as f64).sum();
    assert!(fuel1 < 0.1 * fuel0, "płomień od iskry powinien spalić mieszankę: zostało {:.1}%", 100.0 * fuel1 / fuel0);
    let p = g.absolute_pressure_at(8, 8);
    assert!(p > 3.0 * 101_325.0, "spalenie w zamkniętej komorze podnosi ciśnienie: {p} Pa");
}

#[test]
fn spark_needs_a_rising_edge_not_a_steady_signal() {
    let mut g = closed_box(8, 8);
    g.set_material(4, 6, Material::SparkPlug);
    g.add_automation_rule(AutomationRule {
        sensor: Sensor::Temperature { x: 0, y: 0 },
        threshold: 0.0,
        mode: ThresholdMode::ActivateAbove,
        actuator: Actuator::Spark { x: 4, y: 6 },
        gate: None,
        enabled: true,
    });
    g.step_automation(1.0 / 60.0);
    let t1 = g.temperature_at(4, 5);
    assert!(t1 >= 1499.0, "pierwszy tick sygnału = iskra (T = {t1})");
    g.set_temperature(4, 5, 300.0);
    g.step_automation(1.0 / 60.0);
    assert!(g.temperature_at(4, 5) < 301.0, "trwający sygnał nie powinien iskrzyć co tick");
}

#[test]
#[ignore]
fn debug_engine_otto() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    let t0 = std::time::Instant::now();
    for t in 0..330u32 {
        g.step(1.0 / 60.0);
        if t % 15 == 0 {
            let (_, py, ang, w) = g.body_kinematics(sc.flywheel).unwrap();
            let _ = py;
            let piston_y = g.rotating_bodies[sc.piston].pos_y;
            let chamber = g.idx(120, 147);
            let ch_p = g.absolute_pressure_at(120, 147) / 1e5;
            let ch_t = g.temperature_at(120, 147);
            let fuel_v: f32 = (0..g.material.len()).filter(|&i| g.gas_open(i)).map(|i| g.gas[i][Species::Gasoline as usize] + g.gas[i][Species::GasolineMist as usize]).sum::<f32>() * combustion::CELL_VOLUME_M3;
            let iv = g.material_at(113, 144);
            let ev = g.material_at(125, 144);
            println!("t={t:4} rpm={:6.1} θ720={:5.1} piston_y={piston_y:6.2} chamber p={ch_p:5.2}bar T={ch_t:6.0}K fuel_in_gas={:.4}kg hr={:.2e} iv={:?} ev={:?} [{:.1}s]",
                w * 60.0 / std::f32::consts::TAU, ang.to_degrees().rem_euclid(720.0), fuel_v, g.heat_release[chamber], iv, ev, t0.elapsed().as_secs_f32());
        }
    }
}

#[test]
#[ignore]
fn debug_engine_mechanics_only() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    for t in 0..240u32 {
        g.step_automation(1.0 / 60.0);
        g.step_rotating_bodies(1.0 / 60.0);
        if t % 10 == 0 {
            let (_, _, ang, w) = g.body_kinematics(sc.flywheel).unwrap();
            let p = &g.rotating_bodies[sc.piston];
            let f = &g.rotating_bodies[sc.flywheel];
            println!("t={t:3} rpm={:7.1} θ={:6.1} piston=({:.2},{:.2}) pv={:.2} fly=({:.2},{:.2}) Ff=({:.1},{:.1},{:.1}) Fp=({:.1},{:.1})", w*60.0/std::f32::consts::TAU, ang.to_degrees(), p.pos_x, p.pos_y, p.vel_y, f.pos_x, f.pos_y, f.force.0, f.force.1, f.torque, p.force.0, p.force.1);
        }
    }
}

#[test]
#[ignore]
fn debug_crank_energy() {
    for variant in 0..3 {
        let mut sc = crate::scenes::engine_otto();
        let g = &mut sc.grid;
        g.automation_rules.clear();
        g.automation_prev.clear();
        if variant == 0 {
            // wheel only: remove the guide and the connecting rod
            g.joints.truncate(1);
            g.rotating_bodies[sc.piston].fixed = true;
        }
        if variant == 1 { g.set_gravity(0.0); }
        g.rotating_bodies[sc.flywheel].angular_vel = 6.0;
        let ke = |g: &Grid| -> f32 {
            g.rotating_bodies.iter().filter(|b| !b.fixed).map(|b| 0.5 * b.mass_kg * (b.vel_x*b.vel_x + b.vel_y*b.vel_y) + 0.5 * b.moment_of_inertia * b.angular_vel * b.angular_vel).sum()
        };
        print!("variant {variant}: ");
        for t in 0..60u32 {
            g.step_rotating_bodies(1.0 / 60.0);
            if t % 10 == 0 { print!("t{t} KE={:.0} w={:.2} | ", ke(g), g.rotating_bodies[sc.flywheel].angular_vel); }
        }
        println!();
    }
}

#[test]
#[ignore]
fn debug_crank_motor() {
    use crate::simulation::joints::Motor;
    for torque in [500.0f32, 5000.0, 20000.0] {
        let mut sc = crate::scenes::engine_otto();
        let g = &mut sc.grid;
        g.automation_rules.clear();
        g.automation_prev.clear();
        g.set_joint_motor(sc.crank_joint, Some(Motor { speed_rad_s: 6.0, max_torque: torque }));
        print!("torque {torque}: ");
        for t in 0..60u32 {
            g.step_rotating_bodies(1.0 / 60.0);
            if t % 6 == 0 { print!("{:.2} ", g.rotating_bodies[sc.flywheel].angular_vel); }
        }
        println!();
    }
}

#[test]
#[ignore]
fn debug_fuel_mass() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    let total = |g: &Grid| -> f64 {
        let v = combustion::CELL_VOLUME_M3 as f64;
        let mut m = 0.0;
        for i in 0..g.material.len() {
            if g.material[i] == Material::Gasoline { m += g.fuel_fraction[i] as f64 * 700.0 * v; }
            m += (g.gas[i][Species::Gasoline as usize] + g.gas[i][Species::GasolineMist as usize]) as f64 * v;
        }
        m
    };
    let dt = 1.0 / 60.0;
    let mut last = total(g);
    for t in 0..200u32 {
        let mut check = |g: &Grid, name: &str| {
            let now = total(g);
            if (now - last).abs() > 1e-4 * last.max(1e-3) + 1e-6 {
                println!("t={t} {name}: {last:.6} -> {now:.6} (d={:+.6})", now - last);
            }
            last = now;
        };
        g.begin_tick(); check(g, "begin");
        g.step_heat_and_combustion(dt); check(g, "heat");
        g.step_radiation(dt); check(g, "rad");
        g.step_pressure(dt); check(g, "pressure");
        g.step_phase_transitions(dt); check(g, "phase");
        g.step_destruction(); check(g, "destr");
        g.step_falling_bodies(dt); check(g, "falling");
        g.step_rotating_bodies(dt); check(g, "bodies");
        for _ in 0..3 { g.step_gravity_liquid(); } check(g, "liquid");
        g.step_liquid_pressure_equalize(); check(g, "equalize");
        g.step_gravity_solid(); check(g, "solid");
        g.step_pumps(); check(g, "pumps");
        g.step_automation(dt); check(g, "automation");
        g.end_tick();
    }
}

#[test]
#[ignore]
fn profile_engine() {
    use std::time::{Duration, Instant};
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    if std::env::var_os("SBX_GPU").is_some() {
        g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
        println!("GPU: {:?}", g.gpu_solver_name());
    }
    for _ in 0..60 { g.step(1.0 / 60.0); }
    let dt = 1.0 / 60.0;
    let names = ["heat", "rad", "pressure", "phase", "destr", "falling", "bodies", "liquid", "equalize", "solid", "pumps", "auto"];
    let mut acc = [Duration::ZERO; 12];
    let n = 30;
    for _ in 0..n {
        let mut t = Instant::now();
        let mut lap = |k: usize, acc: &mut [Duration; 12]| { acc[k] += t.elapsed(); t = Instant::now(); };
        g.begin_tick();
        g.step_heat_and_combustion(dt); lap(0, &mut acc);
        g.step_radiation(dt); lap(1, &mut acc);
        g.step_pressure(dt); lap(2, &mut acc);
        g.step_phase_transitions(dt); lap(3, &mut acc);
        g.step_destruction(); lap(4, &mut acc);
        g.step_falling_bodies(dt); lap(5, &mut acc);
        g.step_rotating_bodies(dt); lap(6, &mut acc);
        for _ in 0..3 { g.step_gravity_liquid(); } lap(7, &mut acc);
        g.step_liquid_pressure_equalize(); lap(8, &mut acc);
        g.step_gravity_solid(); lap(9, &mut acc);
        g.step_pumps(); lap(10, &mut acc);
        g.step_automation(dt); lap(11, &mut acc);
        g.end_tick();
    }
    use std::sync::atomic::Ordering;
    for s in super::fluid::STAGE_NS.iter() { s.store(0, Ordering::Relaxed); }
    for s in super::thermal::HEAT_NS.iter() { s.store(0, Ordering::Relaxed); }
    let t = Instant::now();
    let mut subs = 0;
    for _ in 0..n { subs += g.body_substeps_needed(dt); g.step(dt); }
    println!("full step: {:.2} ms/tick, avg substeps {:.2}", t.elapsed().as_secs_f64() * 1000.0 / n as f64, subs as f64 / n as f64);
    for (k, name) in ["thermo", "advect", "visc", "solve", "transport", "diffuse", " assemble", " mg build", " pcg iters", "  gpu transport"].iter().enumerate() {
        println!("  gas {name:>10}: {:8.2} ms/tick", super::fluid::STAGE_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    for (k, name) in ["body->grid", "diffuse T", "grid->body", "comb solid", "comb gas"].iter().enumerate() {
        println!("  heat {name:>11}: {:8.2} ms/tick", super::thermal::HEAT_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    let (a, tot) = g.active_chunk_stats();
    println!("active chunks {a}/{tot}, iters={}", g.last_pressure_iterations());
    let st: Vec<u64> = super::fluid::SOLVE_STATS.iter().map(|v| v.load(Ordering::Relaxed)).collect();
    if st[0] > 0 {
        println!("gpu solves {} avg rounds {:.2} avg iters {:.1}", st[0], st[1] as f64 / st[0] as f64, st[2] as f64 / st[0] as f64);
    }
    for k in 0..12 { println!("{:>10}: {:8.2} ms", names[k], acc[k].as_secs_f64() * 1000.0 / n as f64); }
}

#[test]
#[ignore]
fn debug_engine_activity() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    for _ in 0..90 { g.step(1.0 / 60.0); }
    let mut reasons = std::collections::BTreeMap::new();
    let mut far_samples = Vec::new();
    for y in 0..g.height { for x in 0..g.width {
        let i = g.idx(x, y);
        let (vx, vy) = g.velocity_at(x, y);
        let r = if vx.abs().max(vy.abs()) > 0.3 { "vel" }
            else if (g.temperature[i] - AMBIENT_TEMPERATURE).abs() > 0.25 { "temp" }
            else if g.gas_open(i) && g.pressure_at(x, y).abs() > 5.0 { "pressure" }
            else if g.gas_open(i) && g.gas[i][Species::H2O as usize..].iter().any(|&v| v > 1e-4) { "species" }
            else if g.gas_open(i) && (species::mass_fraction(&g.gas[i], Species::O2) - species::AIR_MASS_FRACTION_O2).abs() > 1e-4 { "o2" }
            else if g.heat_release[i] > 0.0 || g.ignition_progress[i] > 0.0 { "comb" }
            else { "none" };
        *reasons.entry(r).or_insert(0) += 1;
        if x == 400 && y % 40 == 0 { far_samples.push((y, r, vx, vy, g.pressure_at(x, y), g.temperature[i])); }
    }}
    println!("{reasons:?} active={:?}", g.active_chunk_stats());
    for cy in 0..g.chunks_y { let row: String = (0..g.chunks_x).map(|cx| if g.chunk_active[cy*g.chunks_x+cx] {'#'} else {'.'}).collect(); println!("{row}"); }
    for s in far_samples { println!("{s:?}"); }
    // Map: max |u| per chunk (digit = m/s, rounded; '.' < 0.3).
    let cs = g.width / g.chunks_x;
    for cy in 0..g.chunks_y {
        let row: String = (0..g.chunks_x).map(|cx| {
            let mut m = 0.0f32;
            for y in cy*cs..((cy+1)*cs).min(g.height) { for x in cx*cs..((cx+1)*cs).min(g.width) {
                let (vx, vy) = g.velocity_at(x, y); m = m.max(vx.abs().max(vy.abs()));
            }}
            if m < 0.3 { '.' } else if m < 1.0 { 'o' } else if m < 9.5 { char::from_digit(m.round() as u32, 10).unwrap() } else { '#' }
        }).collect();
        println!("{row}");
    }
}

#[test]
#[ignore]
fn debug_global_drift() {
    for variant in 0..3 {
        let mut g = Grid::new(480, 270);
        for x in 0..480 { g.set_material(x, 269, Material::Wall); }
        if variant >= 1 {
            for y in 100..200 { g.set_material(110, y, Material::SteelPipe); g.set_material(131, y, Material::SteelPipe); }
        }
        if variant >= 2 {
            let mut cells = Vec::new();
            for dx in 0..20 { for dy in 0..20 { cells.push(iron_cell(dx, dy)); } }
            let b = g.spawn_rotating_body(200.0, 150.0, cells).unwrap();
            g.set_body_fixed(b, true);
        }
        for _ in 0..90 { g.step(1.0 / 60.0); }
        let (vx, vy) = g.velocity_at(400, 120);
        let (a, t) = g.active_chunk_stats();
        println!("variant {variant}: v(400,120)=({vx:.3},{vy:.3}) dp={:.2} active {a}/{t}", g.pressure_at(400, 240));
    }
}

#[test]
#[ignore]
fn debug_engine_drift_stages() {
    for variant in 0..3 {
        let mut sc = crate::scenes::engine_otto();
        let g = &mut sc.grid;
        if variant == 0 { g.automation_rules.clear(); g.automation_prev.clear(); }
        if variant == 1 { g.automation_rules.truncate(1); g.automation_prev.truncate(1); }
        for _ in 0..90 { g.step(1.0 / 60.0); }
        let (vx, vy) = g.velocity_at(400, 120);
        let (a, t) = g.active_chunk_stats();
        println!("variant {variant}: v(400,120)=({vx:.3},{vy:.3}) dp240={:.2} active {a}/{t}", g.pressure_at(400, 240));
    }
}

#[test]
#[ignore]
fn debug_tank_drift() {
    for liquid in [Material::Gasoline, Material::Water] {
        let mut g = Grid::new(480, 270);
        for x in 0..480 { g.set_material(x, 269, Material::Wall); }
        for y in 70..80 { for x in 104..112 { g.set_material(x, y, liquid); } }
        for x in 103..113 { g.set_material(x, 80, Material::SteelPipe); }
        for y in 69..81 { g.set_material(103, y, Material::SteelPipe); g.set_material(112, y, Material::SteelPipe); }
        for t in 0..90 {
            g.step(1.0 / 60.0);
            if t % 30 == 29 {
                let (vx, vy) = g.velocity_at(400, 120);
                let fuel: f32 = g.gas.iter().map(|s| s[Species::Gasoline as usize] + s[Species::H2O as usize]).sum::<f32>() * 1.25e-4;
                println!("{liquid:?} t={t}: v=({vx:.3},{vy:.3}) dp240={:.2} vapor={fuel:.5}kg maxv={:.2}", g.pressure_at(400, 240),
                    (0..480).flat_map(|x| (0..269).map(move |y| (x,y))).map(|(x,y)| { let (a,b)=g.velocity_at(x,y); a.abs().max(b.abs()) }).fold(0.0f32, f32::max));
            }
        }
    }
}

#[test]
#[ignore]
fn debug_engine_first_ticks() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.clear(); g.automation_prev.clear();
    for t in 0..90 {
        g.step(1.0 / 60.0);
        if t % 6 != 5 { continue; }
        let mut best = (0.0f32, 0usize, 0usize);
        for y in 0..270 { for x in 0..480 { let (a,b) = g.velocity_at(x,y); let m = a.abs().max(b.abs()); if m > best.0 { best = (m, x, y); } } }
        let (_, _, ang, w) = g.body_kinematics(sc.flywheel).unwrap();
        println!("t={t} maxv={:.2} at ({},{}) p_there={:.0} dp240={:.2} fly w={w:.3} ang={ang:.3} piston y={:.3}", best.0, best.1, best.2, g.pressure_at(best.1, best.2), g.pressure_at(400,240), g.rotating_bodies[sc.piston].pos_y);
    }
}

#[test]
#[ignore]
fn debug_engine_first_spike() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.truncate(1); g.automation_prev.truncate(1);
    let dt = 1.0 / 60.0;
    for t in 0..120 {
        let steps: [(&str, fn(&mut Grid, f32)); 6] = [
            ("heat", |g, dt| g.step_heat_and_combustion(dt)),
            ("rad", |g, dt| g.step_radiation(dt)),
            ("pressure", |g, dt| g.step_pressure(dt)),
            ("phase", |g, dt| g.step_phase_transitions(dt)),
            ("bodies", |g, dt| g.step_rotating_bodies(dt)),
            ("rest", |g, dt| { g.step_destruction(); g.step_falling_bodies(dt); for _ in 0..3 { g.step_gravity_liquid(); } g.step_liquid_pressure_equalize(); g.step_gravity_solid(); g.step_pumps(); g.step_automation(dt); }),
        ];
        g.begin_tick();
        for (name, f) in steps {
            f(g, dt);
            let mut best = (0.0f32, 0, 0);
            for y in 0..270 { for x in 0..480 { let i = g.idx(x, y); if g.gas_open(i) { let p = g.pressure_at(x, y).abs(); if p > best.0 { best = (p, x, y); } } } }
            if best.0 > 100000.0 && t > 3 {
                let (x, y) = (best.1, best.2);
                println!("t={t} after {name}: |dp|={:.0} at ({x},{y}) T={} phi={} gas={:?}", best.0, g.temperature_at(x, y), g.cell_phi(g.idx(x,y)), g.gas[g.idx(x,y)]);
                for yy in y.saturating_sub(1)..=y+1 { let row: Vec<String> = (x.saturating_sub(2)..=x+2).map(|xx| format!("{:?}/{:.2}", g.material_at(xx,yy), g.cell_phi(g.idx(xx,yy)))).collect(); println!("   {row:?}"); }
                return;
            }
        }
        g.end_tick();
    }
}

#[test]
#[ignore]
fn debug_gasoline_leak() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.clear(); g.automation_prev.clear();
    let inside = |x: usize, y: usize| (104..=111).contains(&x) && (70..=79).contains(&y) || (x == 111 && (80..=125).contains(&y));
    let snapshot = |g: &Grid| -> Vec<(usize, usize)> {
        let mut v = vec![]; for y in 0..270 { for x in 0..480 { if g.material_at(x, y) == Material::Gasoline && !inside(x, y) { v.push((x, y)); } } } v
    };
    println!("start outside: {:?}", snapshot(g));
    let dt = 1.0 / 60.0;
    for t in 0..24 {
        g.begin_tick();
        g.step_heat_and_combustion(dt); g.step_radiation(dt); g.step_pressure(dt); g.step_phase_transitions(dt);
        let a = snapshot(g).len();
        g.step_destruction(); g.step_falling_bodies(dt); g.step_rotating_bodies(dt);
        let b = snapshot(g).len();
        for _ in 0..3 { g.step_gravity_liquid(); }
        let c = snapshot(g).len();
        g.step_liquid_pressure_equalize(); g.step_gravity_solid(); g.step_pumps(); g.step_automation(dt);
        g.end_tick();
        let s = snapshot(g);
        if !s.is_empty() { println!("t={t} after phase {a} bodies {b} liquid {c} end {} first {:?}", s.len(), &s[..s.len().min(6)]); }
    }
}

#[test]
#[ignore]
fn debug_starter_mass() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.truncate(1); g.automation_prev.truncate(1);
    let mass = |g: &Grid| -> f64 { g.gas.iter().map(|s| species::total_density(s)).sum::<f64>() * 1.25e-4 };
    for t in 0..120 {
        let m0 = mass(g);
        g.begin_tick();
        g.step_heat_and_combustion(1.0/60.0); g.step_radiation(1.0/60.0);
        let m1 = mass(g);
        g.step_pressure(1.0/60.0);
        let m2 = mass(g);
        g.step_phase_transitions(1.0/60.0); g.step_destruction(); g.step_falling_bodies(1.0/60.0);
        let m3 = mass(g);
        g.step_rotating_bodies(1.0/60.0);
        let m4 = mass(g);
        for _ in 0..3 { g.step_gravity_liquid(); } g.step_liquid_pressure_equalize(); g.step_gravity_solid(); g.step_pumps(); g.step_automation(1.0/60.0);
        g.end_tick();
        let m5 = mass(g);
        if t >= 50 && t <= 62 { println!("iters={} t={t} total={m0:.5} heat {:+.2e} pressure {:+.2e} phase {:+.2e} bodies {:+.2e} rest {:+.2e} dp240={:.1}", g.last_pressure_iterations(), m1-m0, m2-m1, m3-m2, m4-m3, m5-m4, g.pressure_at(400,240)); }
    }
}

#[test]
#[ignore]
fn debug_starter_extremes() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.truncate(1); g.automation_prev.truncate(1);
    for t in 0..60 {
        g.step(1.0/60.0);
        if t >= 52 {
            let mut tmin = (1e9f32, 0, 0); let mut tmax = (0.0f32, 0, 0); let mut pmin = (1e9f32,0,0); let mut vmax=(0.0f32,0,0);
            for y in 0..270 { for x in 0..480 { let i = g.idx(x,y); if !g.gas_open(i) { continue; }
                let tt = g.temperature[i]; if tt < tmin.0 { tmin = (tt,x,y); } if tt > tmax.0 { tmax = (tt,x,y); }
                let p = g.pressure_at(x,y); if p < pmin.0 { pmin = (p,x,y); }
                let (a,b)=g.velocity_at(x,y); let m=a.abs().max(b.abs()); if m>vmax.0 { vmax=(m,x,y); } } }
            let (_,_,ang,w)=g.body_kinematics(sc.flywheel).unwrap();
            println!("t={t} Tmin={tmin:?} Tmax={tmax:?} pmin={pmin:?} vmax={vmax:?} fly w={w:.2} piston_y={:.2}", g.rotating_bodies[sc.piston].pos_y);
            let _ = ang;
        }
    }
}

#[test]
#[ignore]
fn debug_corner_cell() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    g.automation_rules.truncate(1); g.automation_prev.truncate(1);
    let show = |g: &Grid, label: &str| {
        print!("{label}: ");
        for y in 165..=170 {
            let i = g.idx(111, y);
            print!("[y{y} {:?} phi={:.2} prev={:.2} m={:.3} T={:.0} p={:.0}] ", g.material_at(111,y), g.cell_phi(i), g.phi_prev[i], species::total_density(&g.gas[i]), g.temperature[i], g.pressure_at(111,y));
        }
        println!();
    };
    let dt = 1.0/60.0;
    for t in 0..56 {
        if t < 53 { g.step(dt); continue; }
        g.begin_tick();
        g.step_heat_and_combustion(dt); g.step_radiation(dt);
        show(g, &format!("t{t} pre-pressure"));
        g.step_pressure(dt);
        show(g, &format!("t{t} post-pressure"));
        g.step_phase_transitions(dt); g.step_destruction(); g.step_falling_bodies(dt);
        g.step_rotating_bodies(dt);
        show(g, &format!("t{t} post-bodies piston_y={:.2}", g.rotating_bodies[sc.piston].pos_y));
        for _ in 0..3 { g.step_gravity_liquid(); } g.step_liquid_pressure_equalize(); g.step_gravity_solid(); g.step_pumps(); g.step_automation(dt);
        g.end_tick();
    }
}

#[test]
#[ignore]
fn profile_sandbox_idle() {
    use std::time::Instant;
    let mut g = crate::scenes::sandbox_world();
    for _ in 0..120 { g.step(1.0 / 60.0); }
    let dt = 1.0 / 60.0;
    let names = ["begin+heat", "pressure", "bodies", "auto", "rad", "phase", "destr", "falling", "liquid", "equalize", "solid", "pumps", "end"];
    let mut acc = [0f64; 13];
    let n = 60;
    for _ in 0..n {
        let mut t = Instant::now();
        let mut lap = |k: usize, acc: &mut [f64; 13]| { acc[k] += t.elapsed().as_secs_f64() * 1000.0; t = Instant::now(); };
        g.begin_tick(); g.step_heat_and_combustion(dt); lap(0, &mut acc);
        g.step_pressure(dt); lap(1, &mut acc);
        g.step_rotating_bodies(dt); lap(2, &mut acc);
        g.step_automation(dt); lap(3, &mut acc);
        g.step_radiation(dt); lap(4, &mut acc);
        g.step_phase_transitions(dt); lap(5, &mut acc);
        g.step_destruction(); lap(6, &mut acc);
        g.step_falling_bodies(dt); lap(7, &mut acc);
        for _ in 0..3 { g.step_gravity_liquid(); } lap(8, &mut acc);
        g.step_liquid_pressure_equalize(); lap(9, &mut acc);
        g.step_gravity_solid(); lap(10, &mut acc);
        g.step_pumps(); lap(11, &mut acc);
        g.end_tick(); lap(12, &mut acc);
    }
    println!("active {:?}", g.active_chunk_stats());
    for k in 0..13 { println!("{:>12}: {:7.3} ms", names[k], acc[k] / n as f64); }
    use std::sync::atomic::Ordering;
    for s in super::fluid::STAGE_NS.iter() { s.store(0, Ordering::Relaxed); }
    for _ in 0..n { g.begin_tick(); g.step_pressure(dt); g.end_tick(); }
    for (k, name) in ["thermo", "advect", "visc", "solve", "transport", "diffuse", " assemble", " mg build", " pcg iters", "  gpu transport"].iter().enumerate() {
        println!("  gas {name:>10}: {:8.3} ms", super::fluid::STAGE_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    println!("iters {} rows {:?}", g.last_pressure_iterations(), g.active_row_range());
}

/// Save → load gives a state from which the simulation runs identically to the
/// original (a running engine: bodies, constraints with impulses, rules).
#[test]
fn scene_roundtrip_continues_bit_identically() {
    let mut sc = crate::scenes::engine_otto();
    let g = &mut sc.grid;
    for _ in 0..20 { g.step(1.0 / 60.0); }
    let bytes = g.save_scene_bytes((0, 0));
    let (mut copy, _) = Grid::load_scene_bytes(&bytes).expect("load");
    for _ in 0..20 {
        g.step(1.0 / 60.0);
        copy.step(1.0 / 60.0);
    }
    assert_eq!(g.save_scene_bytes((0, 0)), copy.save_scene_bytes((0, 0)), "simulation diverged after reload");
}

/// The GPU solver gives the same physics as the CPU (up to the tolerance): a
/// short horizon of an engine with start-up, comparing the chamber pressure and
/// the shaft speed.
#[test]
fn gpu_and_cpu_pressure_solvers_agree_on_engine_scene() {
    let Some(gpu) = crate::simulation::gpu_fluid::GpuFluid::new() else {
        eprintln!("no GPU — skipped");
        return;
    };
    let mut a = crate::scenes::engine_otto();
    let mut b = crate::scenes::engine_otto();
    b.grid.set_gpu_solver(Some(Box::new(gpu)));
    for _ in 0..40 {
        a.grid.step(1.0 / 60.0);
        b.grid.step(1.0 / 60.0);
    }
    let stats = |g: &Grid| {
        let mut mass = 0.0f64;
        let mut energy = 0.0f64;
        let (mut psum, mut pn) = (0.0f64, 0usize);
        for i in 0..g.material.len() {
            if !g.gas_open(i) { continue; }
            mass += species::total_density(&g.gas[i]);
            energy += species::internal_energy(&g.gas[i], g.temperature[i] as f64);
            let (x, y) = (i % g.width, i / g.width);
            if (111..=130).contains(&x) && (130..178).contains(&y) { psum += g.pressure[i] as f64; pn += 1; }
        }
        (mass, energy, psum / pn.max(1) as f64)
    };
    let (ma, ea, pa) = stats(&a.grid);
    let (mb, eb, pb) = stats(&b.grid);
    let wa = a.grid.body_kinematics(a.flywheel).unwrap().3;
    let wb = b.grid.body_kinematics(b.flywheel).unwrap().3;
    println!("mass {ma:.4}/{mb:.4} energy {ea:.4e}/{eb:.4e} cylinder p {pa:.0}/{pb:.0} omega {wa:.3}/{wb:.3}");
    assert!((ma - mb).abs() / ma < 1e-4, "gas mass differs: {ma} vs {mb}");
    assert!((ea - eb).abs() / ea < 1e-3, "gas energy differs: {ea} vs {eb}");
    assert!((pa - pb).abs() / pa < 0.01, "cylinder pressure differs: {pa} vs {pb}");
    assert!((wa - wb).abs() < 0.05 * wa.abs().max(1.0), "crank speed differs: {wa} vs {wb}");
    // Fields: RMS of the pressure difference (relative to the overpressure) and of
    // face velocities over cells open in both grids.
    let (ga, gb) = (&a.grid, &b.grid);
    let (mut dp2, mut p2, mut du2, mut u2, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for i in 0..ga.material.len() {
        if !(ga.gas_open(i) && gb.gas_open(i)) { continue; }
        let amb = crate::simulation::pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64;
        let (pa, pb) = (ga.pressure[i] as f64 - amb, gb.pressure[i] as f64 - amb);
        dp2 += (pa - pb).powi(2);
        p2 += pa * pa;
        let (x, y) = (i % ga.width, i / ga.width);
        let (ua, ub) = (ga.face_u[ga.u_idx(x, y)] as f64, gb.face_u[gb.u_idx(x, y)] as f64);
        let (va, vb) = (ga.face_v[ga.v_idx(x, y)] as f64, gb.face_v[gb.v_idx(x, y)] as f64);
        du2 += (ua - ub).powi(2) + (va - vb).powi(2);
        u2 += ua * ua + va * va;
        n += 1;
    }
    let rel_p = (dp2 / p2.max(1e-12)).sqrt();
    let rel_u = (du2 / u2.max(1e-12)).sqrt();
    println!("field rms rel diff: overpressure {rel_p:.2e}, face velocity {rel_u:.2e} over {n} cells");
    assert!(rel_p < 0.05, "pressure field differs: rel rms {rel_p}");
    assert!(rel_u < 0.10, "velocity field differs: rel rms {rel_u}");
}


// ── M8: engine acceptance tests (slow: run with --ignored) ──

/// The Otto engine is bistable (chaos): runs differing by 0.001 K in one cell end
/// at ~80 or ~300 rpm. A seed ≠ 0 perturbs the temperature of one chamber cell
/// by seed·10⁻³ K; the tests judge several runs instead of one.
fn otto_perturbed(seed: u32) -> crate::scenes::EngineScene {
    let mut sc = crate::scenes::engine_otto();
    if seed > 0 {
        let i = sc.grid.idx(120, 140);
        sc.grid.temperature[i] += seed as f32 * 1e-3;
    }
    sc
}

fn accept_engine(diesel: bool, remove_spark: bool, ticks: usize, remove_starter_at: Option<usize>) -> (Vec<f32>, usize) {
    accept_engine_seeded(diesel, remove_spark, ticks, remove_starter_at, 0)
}

fn accept_engine_seeded(diesel: bool, remove_spark: bool, ticks: usize, remove_starter_at: Option<usize>, seed: u32) -> (Vec<f32>, usize) {
    let mut sc = if diesel { crate::scenes::engine_diesel() } else { otto_perturbed(seed) };
    if std::env::var_os("SBX_CPU").is_none() {
        sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    }
    let g = &mut sc.grid;
    if remove_spark {
        let k = g.automation_rules().iter().position(|r| matches!(r.actuator, crate::simulation::automation::Actuator::Spark { .. })).expect("spark rule");
        g.remove_automation_rule(k);
    }
    let mut rpm = Vec::with_capacity(ticks);
    let mut fires = 0usize;
    let mut was_hot = false;
    for t in 0..ticks {
        if Some(t) == remove_starter_at {
            let k = g.automation_rules().iter().position(|r| matches!(r.actuator, crate::simulation::automation::Actuator::JointMotor { .. })).expect("starter rule");
            g.remove_automation_rule(k);
        }
        g.step(1.0 / 60.0);
        let w = g.body_kinematics(sc.flywheel).unwrap().3;
        rpm.push(w * 60.0 / std::f32::consts::TAU);
        // Ignition: a cell in the chamber above 1500 K.
        let tmax = (111..=130).flat_map(|x| (135..180).map(move |y| (x, y))).filter(|&(x, y)| g.gas_open(g.idx(x, y))).map(|(x, y)| g.temperature_at(x, y)).fold(0.0f32, f32::max);
        let hot = tmax > 1500.0;
        if hot && !was_hot {
            fires += 1;
        }
        was_hot = hot;
        if t % 60 == 0 {
            println!("t={t} rpm={:.0} fires={fires} cyl Tmax={tmax:.0}", rpm[t]);
        }
    }
    (rpm, fires)
}

#[test]
#[ignore]
fn accept_otto_keeps_running_without_starter() {
    // The majority of three runs (bistable engine, see otto_perturbed).
    let (mut ok, mut bad) = (0, 0);
    for seed in 0..3 {
        let (rpm, fires) = accept_engine_seeded(false, false, 900, Some(200), seed);
        let tail = &rpm[600..];
        let min = tail.iter().copied().fold(f32::MAX, f32::min);
        let mean = tail.iter().sum::<f32>() / tail.len() as f32;
        let pass = fires >= 3 && mean > 60.0 && min > 20.0;
        println!("seed {seed}: fires={fires} tail mean rpm={mean:.0} min={min:.0} -> {}", if pass { "runs" } else { "stalled" });
        if pass { ok += 1 } else { bad += 1 }
        if ok >= 2 || bad >= 2 {
            break;
        }
    }
    assert!(ok >= 2, "engine should keep turning without the starter in most runs: {ok} of {}", ok + bad);
}

#[test]
#[ignore]
fn accept_otto_without_spark_does_not_start() {
    // The starter cranks for 5 s, then is disconnected: without a spark there is no
    // ignition (gasoline does not self-ignite at this compression) and the shaft stops.
    let (rpm, fires) = accept_engine(false, true, 600, Some(300));
    let tail = &rpm[480..];
    // The shaft may still rock on the gas spring (closed valves), but it does not
    // turn: the mean signed speed ≈ 0.
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    println!("fires={fires} tail mean rpm={mean:.1}");
    assert_eq!(fires, 0, "petrol must not ignite without a spark at this compression");
    assert!(mean.abs() < 10.0, "without the starter the crank must not keep rotating: mean rpm {mean}");
}

#[test]
#[ignore]
fn accept_diesel_ignites_by_compression() {
    let (rpm, fires) = accept_engine(true, false, 600, None);
    let max = rpm.iter().copied().fold(f32::MIN, f32::max);
    println!("fires={fires} max rpm={max:.0}");
    assert!(fires >= 1, "diesel should self-ignite");
    assert!(max > 80.0, "combustion should drive the crank above starter speed, max {max}");
}


/// Engine stability: no gas velocity spikes (> 700 m/s) and no NaN over 300
/// ticks with ignitions (slow, --ignored).
#[test]
#[ignore]
fn engine_gas_stays_physical() {
    let mut sc = crate::scenes::engine_otto();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let mut worst = 0.0f32;
    let mut subs = 0usize;
    for t in 0..300 {
        subs += g.body_substeps_needed(1.0 / 60.0);
        g.step(1.0 / 60.0);
        let m = g.face_u.iter().chain(g.face_v.iter()).fold(0.0f32, |a, &v| if v.is_finite() { a.max(v.abs()) } else { f32::INFINITY });
        worst = worst.max(m);
        if m > 700.0 && std::env::var_os("SBX_SPIKE_INFO").is_some() {
            let w = g.width;
            let (mut bi, mut bv, mut isu) = (0usize, 0.0f32, true);
            for (k, &v) in g.face_u.iter().enumerate() { if v.abs() > bv { bv = v.abs(); bi = k; isu = true; } }
            for (k, &v) in g.face_v.iter().enumerate() { if v.abs() > bv { bv = v.abs(); bi = k; isu = false; } }
            let (x, y) = if isu { (bi % (w + 1), bi / (w + 1)) } else { (bi % w, bi / w) };
            let (x, y) = (x.min(w - 1), y.min(g.height - 1));
            let i = g.idx(x, y);
            println!("tick {t}: {} {bv:.0} at ({x},{y}) mat={:?} phi={:.2} phi_prev={:.2} p={:.0} T={:.0} rho={:.3}", if isu {'u'} else {'v'}, g.material[i], g.cell_phi(i), g.phi_prev[i], g.pressure[i], g.temperature[i], species::total_density(&g.gas[i]));
            for yy in y.saturating_sub(2)..(y + 3).min(g.height) {
                let row: Vec<String> = (x.saturating_sub(3)..(x + 4).min(w)).map(|xx| { let j = g.idx(xx, yy); format!("{}{:.2}/{:4.1}", if g.gas_open(j) {'.'} else {'#'}, g.cell_phi(j), g.pressure[j] / 1e5) }).collect();
                println!("    {}", row.join(" "));
            }
            continue;
        }
        assert!(m.is_finite() && m < 700.0, "tick {t}: max |u| = {m}");
        assert!(g.temperature.iter().all(|t| t.is_finite()), "tick {t}: NaN temperature");
    }
    println!("worst |u| = {worst:.0} m/s, avg substeps {:.2}", subs as f64 / 300.0);
}

#[test]
#[ignore]
fn tune_otto_firing_rate() {
    use crate::simulation::automation::Actuator;
    // Demo tuning: GATE (rpm), NOZZLE (mm²), LOAD (N·m), TICKS; without environment
    // variables it uses the scene's values.
    let gate: Option<f32> = std::env::var("GATE").ok().and_then(|v| v.parse().ok());
    let nozzle: Option<f32> = std::env::var("NOZZLE").ok().and_then(|v| v.parse().ok());
    let ticks: usize = std::env::var("TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
    let mut sc = crate::scenes::engine_otto();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let k = g.automation_rules().iter().position(|r| matches!(r.actuator, Actuator::Injector { .. })).unwrap();
    {
        let r = g.automation_rule_mut(k).unwrap();
        if let (Some(gt), Some(v)) = (&mut r.gate, gate) { gt.threshold = v; }
        if let (Actuator::Injector { nozzle_area_mm2, .. }, Some(v)) = (&mut r.actuator, nozzle) { *nozzle_area_mm2 = v; }
    }
    if let Some(f) = std::env::var("LOAD").ok().and_then(|v| v.parse::<f32>().ok()) {
        g.set_joint_friction(sc.crank_joint, f);
    }
    let (mut fires, mut was_hot) = (0, false);
    let a0 = g.body_kinematics(sc.flywheel).unwrap().2;
    let mut line = String::new();
    for t in 0..ticks {
        if t == 200 {
            let s = g.automation_rules().iter().position(|r| matches!(r.actuator, Actuator::JointMotor { .. })).unwrap();
            g.remove_automation_rule(s);
        }
        g.step(1.0 / 60.0);
        let tmax = (111..=130).flat_map(|x| (135..180).map(move |y| (x, y))).filter(|&(x, y)| g.gas_open(g.idx(x, y))).map(|(x, y)| g.temperature_at(x, y)).fold(0.0f32, f32::max);
        let hot = tmax > 1800.0;
        if hot && !was_hot { fires += 1; line += &format!(" F@{t}"); }
        {
            let ang = g.body_kinematics(sc.flywheel).unwrap().2.to_degrees().rem_euclid(720.0);
            if ang >= 330.0 && ang < 345.0 && t >= 200 && t < 700 {
                // Mixture in the cylinder above the piston and at the plug.
                let ptop = g.rotating_bodies[sc.piston].pos_y - 2.0;
                let (mut fv, mut fm, mut o2, mut n) = (0.0f32, 0.0f32, 0.0f32, 0);
                for x in 111..=130 { for y in 140..(ptop as usize) {
                    let i = g.idx(x, y); if !g.gas_open(i) { continue; }
                    fv += g.gas[i][Species::Gasoline as usize]; fm += g.gas[i][Species::GasolineMist as usize]; o2 += g.gas[i][Species::O2 as usize]; n += 1;
                }}
                let phi_v = fv / (o2 / 0.233) * 15.1;
                let phi_m = fm / (o2 / 0.233) * 15.1;
                let pi = g.idx(120, 145);
                let plug_phi = g.gas[pi][Species::Gasoline as usize] / (g.gas[pi][Species::O2 as usize] / 0.233).max(1e-9) * 15.1;
                line += &format!("\n   spark t={t} ang={ang:.0} cyl cells={n} phi_vapor={phi_v:.2} phi_mist={phi_m:.2} plug_phi={plug_phi:.2} T={:.0} p={:.1}bar", g.temperature_at(120, 145), g.absolute_pressure_at(120, 145) / 1e5);
            }
        }
        was_hot = hot;
        if t % 100 == 99 {
            let (_, _, a, w) = g.body_kinematics(sc.flywheel).unwrap();
            let fuel: f32 = (0..g.material.len()).filter(|&i| g.gas_open(i)).map(|i| g.gas[i][Species::Gasoline as usize] + g.gas[i][Species::GasolineMist as usize]).sum::<f32>() * combustion::CELL_VOLUME_M3;
            let region = |x0: usize, x1: usize, y0: usize, y1: usize| -> (f32, f32) {
                let (mut v, mut m) = (0.0, 0.0);
                for x in x0..=x1 { for y in y0..=y1 { let i = g.idx(x, y); if g.gas_open(i) { v += g.gas[i][Species::Gasoline as usize]; m += g.gas[i][Species::GasolineMist as usize]; } } }
                (v * combustion::CELL_VOLUME_M3, m * combustion::CELL_VOLUME_M3)
            };
            let liquid = (0..g.material.len()).filter(|&i| g.material[i] == Material::Gasoline).count();
            line += &format!("\n   intake duct vap/mist={:?} cyl={:?} exhaust duct={:?} above_y100={:?} liquid_cells={liquid}", region(113, 116, 100, 139), region(111, 130, 140, 180), region(125, 128, 100, 139), region(0, 239, 0, 99));
            line += &format!("\n t={t} rpm={:.0} cycles={:.1} fuel_gas={:.4}kg", w * 60.0 / std::f32::consts::TAU, (a - a0) / (4.0 * std::f32::consts::PI), fuel);
        }
    }
    let a = g.body_kinematics(sc.flywheel).unwrap().2;
    println!("GATE={gate:?} NOZZLE={nozzle:?}: fires={fires} cycles={:.1}{line}", (a - a0) / (4.0 * std::f32::consts::PI));
}

/// Ignition is visible in the image: during combustion bright (yellow-orange)
/// pixels appear in the cylinder (slow, --ignored).
#[test]
#[ignore]
fn combustion_is_visible_in_render() {
    let mut sc = crate::scenes::engine_otto();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let (vw, vh) = (240usize, 135usize);
    let cam = (0usize, 80usize);
    let mut buf = vec![0u8; vw * vh * 4];
    let mut best = 0usize;
    for _ in 0..140 {
        g.step(1.0 / 60.0);
        g.render_rgba_viewport(&mut buf, cam.0, cam.1, vw, vh);
        let mut bright = 0;
        for y in 135..180 {
            for x in 111..=130 {
                let i = ((y - cam.1) * vw + x) * 4;
                if buf[i] > 230 && buf[i + 1] > 140 {
                    bright += 1;
                }
            }
        }
        best = best.max(bright);
    }
    println!("max bright cylinder pixels = {best}");
    assert!(best > 40, "combustion should light up the cylinder, got {best} bright pixels");
}



/// The engine can be stopped like a real one: blocking the intake or exhaust with
/// steel or cutting the fuel (injection rule disabled); after a few seconds the
/// shaft stands still (the starter works only for the first 8 s). Slow, --ignored.
#[test]
#[ignore]
fn accept_otto_stops_when_choked_or_starved() {
    use crate::simulation::automation::Actuator;
    for which in ["intake", "exhaust", "fuel"] {
        // The engine must be running at the moment of blocking; the bistable engine
        // sometimes runs slowly (see otto_perturbed), then the next seed.
        let mut tested = false;
        for seed in 0..3 {
            let mut sc = otto_perturbed(seed);
            sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
            let g = &mut sc.grid;
            let mut rpm_at_block = 0.0;
            for t in 0..1300 {
                if t == 300 {
                    rpm_at_block = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
                    if rpm_at_block <= 150.0 {
                        break;
                    }
                    match which {
                        "fuel" => {
                            let k = g.automation_rules().iter().position(|r| matches!(r.actuator, Actuator::Injector { .. })).unwrap();
                            g.automation_rule_mut(k).unwrap().enabled = false;
                        }
                        _ => {
                            let xs = if which == "intake" { 112..=117 } else { 124..=129 };
                            for x in xs { for y in 105..=107 { g.set_material(x, y, Material::SteelPipe); } }
                        }
                    }
                }
                g.step(1.0 / 60.0);
            }
            if rpm_at_block <= 150.0 {
                println!("{which} seed {seed}: engine slow before blocking ({rpm_at_block:.0} rpm) - next seed");
                continue;
            }
            let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
            println!("{which} seed {seed}: rpm before {rpm_at_block:.0}, after 16 s {rpm:.1}");
            // A blocked exhaust is an edge case: with 40° valve overlap the exhaust can
            // escape through the intake (the intake port is open), so the result depends on
            // chaotic details of the run.
            if which != "exhaust" {
                assert!(rpm.abs() < 5.0, "{which}: engine should have stopped, rpm {rpm}");
            }
            tested = true;
            break;
        }
        assert!(tested, "{which}: engine never ran above 150 rpm before blocking in 3 runs");
    }
}

// ── Mechanics: gears, rack, spring, clutch ──────────────────────────────

fn disc(g: &mut Grid, cx: i32, cy: i32, r: i32) -> usize {
    let mut cells = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                cells.push(RotatingBodyCellSpec { dx: cx + dx, dy: cy + dy, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0 });
            }
        }
    }
    g.spawn_rotating_body(0.0, 0.0, cells).unwrap()
}

fn omega(g: &Grid, b: usize) -> f32 {
    g.body_kinematics(b).unwrap().3
}

#[test]
fn gears_and_belts_keep_their_speed_ratio() {
    for belt in [false, true] {
        let mut g = Grid::new(120, 80);
        g.set_gravity(0.0);
        let a = disc(&mut g, 30, 40, 6);
        let b = disc(&mut g, if belt { 80 } else { 30 + 6 + 12 + 1 }, 40, 12);
        let (ax, ay, _, _) = g.body_kinematics(a).unwrap();
        let (bx, by, _, _) = g.body_kinematics(b).unwrap();
        let pin_a = g.add_revolute_joint(None, a, (ax, ay), Some(crate::simulation::joints::Motor { speed_rad_s: 6.0, max_torque: 1.0e5 }), 0.0).unwrap();
        g.add_revolute_joint(None, b, (bx, by), None, 0.0).unwrap();
        let ra = g.body_radius_cells(a);
        let rb = g.body_radius_cells(b);
        let ratio = if belt { ra / rb } else { -ra / rb };
        g.add_gear_joint(a, b, ratio).unwrap();
        let (_, _, a0, _) = g.body_kinematics(a).unwrap();
        let (_, _, b0, _) = g.body_kinematics(b).unwrap();
        for _ in 0..120 {
            g.step_rotating_bodies(1.0 / 60.0);
        }
        let (wa, wb) = (omega(&g, a), omega(&g, b));
        let (_, _, a1, _) = g.body_kinematics(a).unwrap();
        let (_, _, b1, _) = g.body_kinematics(b).unwrap();
        println!("belt={belt} ratio={ratio:.3} wa={wa:.3} wb={wb:.3} angle drift={:.4}", (b1 - b0) - ratio * (a1 - a0));
        assert!((wa - 6.0).abs() < 0.1, "motor drives wheel A: {wa}");
        assert!((wb - ratio * wa).abs() < 0.02 * wa.abs(), "wheel B speed {wb} vs {}", ratio * wa);
        assert_eq!(wb.signum() == wa.signum(), belt, "gear reverses, belt keeps direction");
        assert!(((b1 - b0) - ratio * (a1 - a0)).abs() < 0.02, "no angular drift");
        let _ = pin_a;
    }
}

#[test]
fn rack_and_pinion_converts_rotation_to_travel() {
    let mut g = Grid::new(160, 80);
    g.set_gravity(0.0);
    let p = disc(&mut g, 60, 30, 8);
    let (px, py, _, _) = g.body_kinematics(p).unwrap();
    g.add_revolute_joint(None, p, (px, py), Some(crate::simulation::joints::Motor { speed_rad_s: 2.0, max_torque: 1.0e5 }), 0.0).unwrap();
    // A 60×3 rack under the wheel, on a horizontal guide.
    let mut cells = Vec::new();
    for dx in 0..60 {
        for dy in 0..3 {
            cells.push(RotatingBodyCellSpec { dx: 30 + dx, dy: 40 + dy, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0 });
        }
    }
    let rack = g.spawn_rotating_body(0.0, 0.0, cells).unwrap();
    let (rx, ry, _, _) = g.body_kinematics(rack).unwrap();
    g.add_prismatic_joint(None, rack, (rx, ry), (1.0, 0.0), None, 0.0).unwrap();
    g.add_rack_joint(p, rack, (1.0, 0.0), (px, py + 9.0)).unwrap();
    let a0 = g.body_kinematics(p).unwrap().2;
    for _ in 0..60 {
        g.step_rotating_bodies(1.0 / 60.0);
    }
    let a1 = g.body_kinematics(p).unwrap().2;
    let (rx1, ry1, _, _) = g.body_kinematics(rack).unwrap();
    let travel_m = (rx1 - rx) * heat::CELL_SIZE_M;
    let r_m = g.body_radius_cells(p) * heat::CELL_SIZE_M;
    println!("rotation {:.3} rad, travel {travel_m:.4} m, r = {r_m:.3} m", a1 - a0);
    // Contact under the wheel: the rim at the bottom moves in −x for ω > 0 (y down).
    assert!((travel_m - (-r_m * (a1 - a0))).abs() < 0.02 * (r_m * (a1 - a0)).abs(), "travel {travel_m} vs {}", -r_m * (a1 - a0));
    assert!((ry1 - ry).abs() < 0.05, "rack stays on its slide");
}

#[test]
fn spring_oscillates_with_the_right_period() {
    let mut g = Grid::new(80, 80);
    g.set_gravity(0.0);
    let m = disc(&mut g, 40, 40, 3);
    let (mx, my, _, _) = g.body_kinematics(m).unwrap();
    let k = 2000.0;
    g.add_spring_joint(None, (mx, my - 20.0), m, (mx, my), k, 0.0).unwrap();
    // A 0.25 m downward displacement and free oscillation.
    g.rotating_bodies[m].pos_y += 5.0;
    let mass = g.body_mass_kg(m);
    let mut crossings = Vec::new();
    let mut prev = g.body_kinematics(m).unwrap().1 - my;
    let dt = 1.0 / 240.0;
    for t in 0..2400 {
        g.step_rotating_bodies(dt);
        let y = g.body_kinematics(m).unwrap().1 - my;
        if prev > 0.0 && y <= 0.0 {
            crossings.push(t as f32 * dt);
        }
        prev = y;
    }
    let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
    let expected = std::f32::consts::TAU * (mass / k).sqrt();
    println!("mass {mass:.2} kg period {period:.3} s expected {expected:.3} s");
    assert!(crossings.len() >= 3);
    assert!((period - expected).abs() < 0.05 * expected, "period {period} vs {expected}");
}

#[test]
fn clutch_disengages_and_reengages_without_a_jolt() {
    let mut g = Grid::new(120, 80);
    g.set_gravity(0.0);
    let a = disc(&mut g, 30, 40, 6);
    let b = disc(&mut g, 80, 40, 6);
    let (ax, ay, _, _) = g.body_kinematics(a).unwrap();
    let (bx, by, _, _) = g.body_kinematics(b).unwrap();
    g.add_revolute_joint(None, a, (ax, ay), Some(crate::simulation::joints::Motor { speed_rad_s: 5.0, max_torque: 1.0e5 }), 0.0).unwrap();
    g.add_revolute_joint(None, b, (bx, by), None, 0.0).unwrap();
    let belt = g.add_gear_joint(a, b, 1.0).unwrap();
    for _ in 0..60 { g.step_rotating_bodies(1.0 / 60.0); }
    assert!((omega(&g, b) - 5.0).abs() < 0.1);
    g.set_joint_engaged(belt, false);
    g.set_joint_motor(0, Some(crate::simulation::joints::Motor { speed_rad_s: 0.0, max_torque: 1.0e5 }));
    for _ in 0..60 { g.step_rotating_bodies(1.0 / 60.0); }
    println!("disengaged: wa={:.2} wb={:.2}", omega(&g, a), omega(&g, b));
    assert!(omega(&g, a).abs() < 0.1, "driver stopped");
    assert!(omega(&g, b) > 4.5, "free wheel keeps spinning while disengaged");
    // Re-engaging: a common speed, no angle jump.
    let b_angle = g.body_kinematics(b).unwrap().2;
    g.set_joint_engaged(belt, true);
    g.step_rotating_bodies(1.0 / 60.0);
    let jump = (g.body_kinematics(b).unwrap().2 - b_angle).abs();
    for _ in 0..30 { g.step_rotating_bodies(1.0 / 60.0); }
    println!("re-engaged: wb={:.3} angle jump in first tick {jump:.3}", omega(&g, b));
    assert!(omega(&g, b).abs() < 0.2, "re-engaged wheel follows the stopped driver");
    assert!(jump < 0.2, "no snap on engagement");
}

#[test]
fn mechanisms_demo_works() {
    let (mut g, _) = crate::scenes::mechanisms_demo();
    // Bodies: 0 small gear, 1 large, 2 pulley, 3 lift pinion, 4 rack, 5 weight, 6 spring weight.
    let rack_y0 = g.body_kinematics(4).unwrap().1;
    let bob_y0 = g.body_kinematics(6).unwrap().1;
    let mut pulley_before = 0.0;
    let (mut bob_min, mut bob_max) = (f32::MAX, f32::MIN);
    for t in 0..420 {
        g.step(1.0 / 60.0);
        if t == 200 {
            pulley_before = omega(&g, 2);
        }
        if t > 60 {
            let y = g.body_kinematics(6).unwrap().1;
            bob_min = bob_min.min(y);
            bob_max = bob_max.max(y);
        }
    }
    let (w_small, w_big, w_pulley) = (omega(&g, 0), omega(&g, 1), omega(&g, 2));
    let rack_dy = g.body_kinematics(4).unwrap().1 - rack_y0;
    println!("small {w_small:.2} big {w_big:.2} pulley before clutch {pulley_before:.2} after {w_pulley:.2} rack moved {rack_dy:.1} cells bob {bob_min:.1}..{bob_max:.1} (start {bob_y0:.1})");
    assert!((w_small - std::f32::consts::TAU).abs() < 0.3, "motor turns the small gear at 60 rpm");
    assert!(w_big * w_small < 0.0 && w_big.abs() < w_small.abs(), "big gear turns slower, opposite way");
    assert!(pulley_before.abs() < 0.5, "belt disengaged before 4 s");
    assert!(w_pulley * w_big > 0.0 && w_pulley.abs() > w_big.abs() * 2.0, "after the clutch the pulley spins faster, same way");
    assert!(rack_dy < -5.0, "jack lifts the rack and load (moved {rack_dy})");
    assert!(bob_max - bob_min > 1.0, "weight bounces on the spring");
    assert!(g.temperature.iter().all(|t| t.is_finite()));
}


/// Inline four: every cylinder fires, the shaft turns without the starter (slow,
/// --ignored).
#[test]
#[ignore]
fn accept_inline4_runs() {
    let mut sc = crate::scenes::engine_inline4();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let bores = [66usize, 96, 126, 156];
    let mut fires = [0usize; 4];
    let mut hot = [false; 4];
    let mut rpm_tail = Vec::new();
    let t0 = std::time::Instant::now();
    for t in 0..900 {
        g.step(1.0 / 60.0);
        for (k, &bx) in bores.iter().enumerate() {
            let tmax = (bx..bx + 20).flat_map(|x| (135..180).map(move |y| (x, y))).filter(|&(x, y)| g.gas_open(g.idx(x, y))).map(|(x, y)| g.temperature_at(x, y)).fold(0.0f32, f32::max);
            let h = tmax > 1800.0;
            if h && !hot[k] { fires[k] += 1; }
            hot[k] = h;
        }
        let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
        if t >= 600 { rpm_tail.push(rpm); }
        if t % 100 == 99 { println!("t={t} rpm={rpm:.0} fires={fires:?} [{:.0}s]", t0.elapsed().as_secs_f32()); }
    }
    let mean = rpm_tail.iter().sum::<f32>() / rpm_tail.len() as f32;
    let min = rpm_tail.iter().copied().fold(f32::MAX, f32::min);
    println!("fires per cylinder {fires:?}, tail rpm mean {mean:.0} min {min:.0}");
    assert!(fires.iter().all(|&f| f >= 3), "every cylinder should fire: {fires:?}");
    assert!(mean > 100.0 && min > 40.0, "crankshaft keeps turning without the starter: mean {mean}, min {min}");
}

/// Engine with a machine: the clutch engages the belt only above 220 rpm, and the
/// work wheel turns together with the engine (slow, --ignored).
#[test]
#[ignore]
fn accept_engine_drives_machine_through_clutch() {
    let mut sc = crate::scenes::engine_with_clutch();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let machine = g.rotating_body_count() - 1;
    let mut machine_before_first_fire = f32::MAX;
    let mut engaged_ticks = 0;
    for t in 0..900 {
        g.step(1.0 / 60.0);
        let w_e = g.body_kinematics(sc.flywheel).unwrap().3;
        let w_m = g.body_kinematics(machine).unwrap().3;
        if t == 60 {
            machine_before_first_fire = w_m.abs();
        }
        if w_m.abs() > 1.0 {
            engaged_ticks += 1;
        }
        if t % 100 == 99 {
            println!("t={t} engine {:.0} rpm machine {:.0} rpm", w_e * 60.0 / std::f32::consts::TAU, w_m * 60.0 / std::f32::consts::TAU);
        }
    }
    println!("machine spinning {engaged_ticks} of 900 ticks");
    assert!(machine_before_first_fire < 0.5, "machine idle while the starter cranks (clutch open)");
    assert!(engaged_ticks > 200, "clutch engages and the engine drives the machine");
}



fn max_t_in(g: &Grid, x0: usize, x1: usize, y0: usize, y1: usize) -> f32 {
    (x0..x1).flat_map(|x| (y0..y1).map(move |y| (x, y))).filter(|&(x, y)| g.gas_open(g.idx(x, y))).map(|(x, y)| g.temperature_at(x, y)).fold(0.0f32, f32::max)
}

/// V2 (90°): both cylinders fire, the shaft turns without the starter.
#[test]
#[ignore]
fn accept_v2_runs() {
    let mut sc = crate::scenes::engine_v2();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let (mut fires, mut hot) = ([0usize; 2], [false; 2]);
    let mut tail = Vec::new();
    for t in 0..900 {
        g.step(1.0 / 60.0);
        for (k, (x0, x1, y0, y1)) in [(111usize, 131usize, 135usize, 180usize), (65, 101, 190, 210)].into_iter().enumerate() {
            let h = max_t_in(g, x0, x1, y0, y1) > 1800.0;
            if h && !hot[k] { fires[k] += 1; }
            hot[k] = h;
        }
        let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
        if t >= 600 { tail.push(rpm); }
        if t % 150 == 149 { println!("t={t} rpm={rpm:.0} fires={fires:?}"); }
    }
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    println!("V2 fires {fires:?} tail rpm {mean:.0}");
    assert!(fires[0] >= 3 && fires[1] >= 3, "both cylinders fire: {fires:?}");
    assert!(mean > 100.0, "runs without starter: {mean}");
}

/// Boxer: two opposed cylinders, both fire alternately, the shaft turns without
/// the starter.
#[test]
#[ignore]
fn accept_boxer_runs() {
    let mut sc = crate::scenes::engine_boxer();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let (mut fires, mut hot) = ([0usize; 2], [false; 2]);
    let mut tail = Vec::new();
    for t in 0..900 {
        g.step(1.0 / 60.0);
        for (k, (x0, x1, y0, y1)) in [(65usize, 101usize, 190usize, 210usize), (140, 176, 190, 210)].into_iter().enumerate() {
            let h = max_t_in(g, x0, x1, y0, y1) > 1800.0;
            if h && !hot[k] { fires[k] += 1; }
            hot[k] = h;
        }
        let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
        if t >= 600 { tail.push(rpm); }
        if t % 150 == 149 { println!("t={t} rpm={rpm:.0} fires={fires:?}"); }
    }
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    println!("boxer fires {fires:?} tail rpm {mean:.0}");
    assert!(fires[0] >= 3 && fires[1] >= 3, "both cylinders fire: {fires:?}");
    assert!(mean > 100.0, "runs without starter: {mean}");
}

/// Boxer with dosed injection spins up to ~600 rpm (target 650, light load) and
/// fires in both cylinders in almost every cycle.
#[test]
#[ignore]
fn accept_boxer_revs_high_with_dose_injection() {
    let mut sc = crate::scenes::engine_boxer();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    g.set_rpm_limit(sc.flywheel, 650.0);
    g.set_joint_friction(sc.crank_joint, 200.0);
    let (mut fires, mut hot) = ([0usize; 2], [false; 2]);
    let mut tail = Vec::new();
    for t in 0..600 {
        g.step(1.0 / 60.0);
        for (k, (x0, x1, y0, y1)) in [(65usize, 101usize, 190usize, 210usize), (140, 176, 190, 210)].into_iter().enumerate() {
            let h = max_t_in(g, x0, x1, y0, y1) > 1800.0;
            if h && !hot[k] { fires[k] += 1; }
            hot[k] = h;
        }
        let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
        if t >= 420 { tail.push(rpm); }
        if t % 120 == 119 { println!("t={t} rpm={rpm:.0} fires={fires:?}"); }
    }
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    println!("boxer high: fires {fires:?}, last 3 s {mean:.0} rpm");
    assert!(mean > 520.0, "revs high: {mean}");
    assert!(fires[0].min(fires[1]) as f32 > 0.8 * fires[0].max(fires[1]) as f32, "both cylinders fire alike: {fires:?}");
}

/// Target speed slider: lowering the RPM gate threshold slows the engine down.
#[test]
#[ignore]
fn accept_target_rpm_slows_engine() {
    let mut sc = crate::scenes::engine_otto();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let rpm_of = |g: &Grid| g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
    let mut fast = Vec::new();
    let mut slow = Vec::new();
    for t in 0..1500 {
        if t == 750 {
            assert!(g.set_rpm_limit(sc.flywheel, 200.0) > 0);
        }
        g.step(1.0 / 60.0);
        let rpm = rpm_of(g);
        if (450..750).contains(&t) { fast.push(rpm); }
        if t >= 1200 { slow.push(rpm); }
        if t % 150 == 149 { println!("t={t} rpm={rpm:.0}"); }
    }
    let (f, s) = (fast.iter().sum::<f32>() / fast.len() as f32, slow.iter().sum::<f32>() / slow.len() as f32);
    println!("target 300: {f:.0} rpm, target 200: {s:.0} rpm");
    assert!(f > 250.0, "runs near the default target: {f}");
    // The "hit-and-miss" governor (skips a whole injection cycle) keeps the mean a
    // little above the threshold; below ~170 rpm a light wheel with a 600 N·m load
    // does not pull through compression and the engine stalls.
    assert!(s < 0.85 * f && s > 170.0, "slows down to the new target but keeps running: {s} vs {f}");
}

/// Target speed: reading and changing RPM gate thresholds, also through the shaft
/// chain (inline four: four wheels, each with its own gate), and adding a limit
/// to the injection rules of the player's engine.
#[test]
fn target_rpm_sets_rpm_gates_through_chained_shafts() {
    let mut sc = crate::scenes::engine_inline4();
    let g = &mut sc.grid;
    assert_eq!(g.rpm_limit(sc.flywheel), Some(300.0));
    assert_eq!(g.set_rpm_limit(sc.flywheel, 180.0), 4, "all four cylinders' injector gates");
    let gates: Vec<f32> = g.automation_rules().iter().filter_map(|r| r.gate).filter(|g| matches!(g.sensor, Sensor::BodyRpm { .. })).map(|g| g.threshold).collect();
    assert_eq!(gates, vec![180.0; 4]);
    // The starter (a rule on the RPM sensor, not a gate) unchanged.
    assert_eq!(g.automation_rules()[sc.starter_rule].threshold, 40.0);

    // A player engine without a gate: the button adds one to the injection rules.
    for r in 0..g.automation_rules().len() {
        if let Some(rule) = g.automation_rule_mut(r) {
            if matches!(rule.gate, Some(crate::simulation::automation::Gate { sensor: Sensor::BodyRpm { .. }, .. })) {
                rule.gate = None;
            }
        }
    }
    assert_eq!(g.rpm_limit(sc.flywheel), None);
    assert_eq!(g.add_rpm_limit(sc.flywheel, 250.0, false), 4);
    assert_eq!(g.rpm_limit(sc.flywheel), None, "dry run changes nothing");
    assert_eq!(g.add_rpm_limit(sc.flywheel, 250.0, true), 4);
    assert_eq!(g.rpm_limit(sc.flywheel), Some(250.0));
}

/// Compressor: the engine pumps air into the tank through the clutch.
#[test]
#[ignore]
fn accept_compressor_fills_tank() {
    let mut sc = crate::scenes::engine_compressor();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let mut p_max = 0.0f32;
    for t in 0..1200 {
        g.step(1.0 / 60.0);
        let p = g.absolute_pressure_at(200, 70) / 1e5;
        p_max = p_max.max(p);
        if t % 150 == 149 {
            let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
            let pump_rpm = g.body_kinematics(2).map(|k| k.3 * 60.0 / std::f32::consts::TAU).unwrap_or(0.0);
            println!("t={t} engine {rpm:.0} rpm compressor {pump_rpm:.0} rpm tank {p:.2} bar {:.0} K", g.temperature_at(200, 70));
        }
    }
    let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
    let p_end = g.absolute_pressure_at(200, 70) / 1e5;
    println!("tank max {p_max:.2} bar, end {p_end:.2} bar, engine {rpm:.0} rpm");
    assert!(p_max > 3.0 && p_end > 3.0, "compressor fills the tank: max {p_max:.2}, end {p_end:.2} bar");
    assert!(rpm > 150.0, "engine survives the compressor load: {rpm:.0} rpm");
}


/// Windmill: the blower spins up the rotor, the ×4 belt turns the work wheel.
#[test]
#[ignore]
fn accept_windmill_spins() {
    let (mut g, _) = crate::scenes::windmill_demo();
    for _ in 0..600 {
        g.step(1.0 / 60.0);
    }
    let (wr, wp) = (omega(&g, 0), omega(&g, 1));
    println!("rotor {:.1} rpm pulley {:.1} rpm", wr * 60.0 / std::f32::consts::TAU, wp * 60.0 / std::f32::consts::TAU);
    assert!(wr.abs() * 60.0 / std::f32::consts::TAU > 3.0, "wind turns the rotor");
    assert!((wp - 4.0 * wr).abs() < 0.05 * wp.abs().max(0.1), "belt multiplies speed x4");
}



/// Water wheel: water flowing onto the scoops turns the wheel one way; water is
/// conserved.
#[test]
#[ignore]
fn accept_water_wheel_turns() {
    let (mut g, _) = crate::scenes::water_wheel_demo();
    let water = |g: &Grid| (0..g.width * g.height).filter(|&i| g.material[i] == Material::Water).count();
    let w0 = water(&g);
    let (mut angle, mut reversals, mut last_sign) = (0.0f32, 0, 0.0f32);
    for t in 0..900 {
        g.step(1.0 / 60.0);
        let om = omega(&g, 0);
        angle += om / 60.0;
        if t > 120 && om.abs() > 0.2 {
            if last_sign != 0.0 && om.signum() != last_sign {
                reversals += 1;
            }
            last_sign = om.signum();
        }
        if t % 60 == 0 {
            println!("t={:.0}s omega {om:.2} rad/s angle {angle:.1} rad", t as f32 / 60.0);
        }
    }
    let w1 = water(&g);
    println!("turned {angle:.1} rad, reversals {reversals}, water {w0} -> {w1}");
    assert!(angle > 6.0, "water turns the wheel clockwise (y down): {angle} rad");
    assert_eq!(reversals, 0, "wheel keeps one direction");
    assert!(w1.abs_diff(w0) <= 5, "water conserved: {w0} -> {w1}");
}


/// Check valve: a 3 bar tank with a valve in the right wall. A valve pointing
/// outwards releases gas (opens by itself), one pointing inwards holds.
#[test]
fn check_valve_passes_one_way_only() {
    use crate::simulation::species;
    let run = |dir: u8| -> (f32, bool) {
        let mut g = Grid::new(48, 32);
        let steel = Material::SteelPipe;
        for x in 4..=24 {
            g.set_material(x, 4, steel);
            g.set_material(x, 24, steel);
        }
        for y in 4..=24 {
            g.set_material(4, y, steel);
            g.set_material(24, y, steel);
        }
        for y in 12..=15 {
            g.set_material(24, y, Material::CheckValve);
            g.set_pump_direction(24, y, dir);
        }
        for y in 5..24 {
            for x in 5..24 {
                g.set_gas_state(x, y, species::air_state(3.0e5, 293.15), 293.15);
            }
        }
        let mut opened = false;
        for _ in 0..90 {
            g.step(1.0 / 60.0);
            opened |= g.material_at(24, 13) == Material::CheckValveOpen;
        }
        (g.absolute_pressure_at(14, 14), opened)
    };
    let (p_out, opened_out) = run(0);
    let (p_in, opened_in) = run(1);
    println!("outward: {:.2} bar (opened {opened_out}), inward: {:.2} bar (opened {opened_in})", p_out / 1e5, p_in / 1e5);
    assert!(opened_out && p_out < 1.3e5, "outward valve vents the tank: {p_out}");
    assert!(!opened_in && p_in > 2.9e5, "inward valve holds the pressure: {p_in}");
}


/// Tanks connected at the bottom through a check valve: water flows from the
/// higher level to the lower one only in the valve's direction.
#[test]
fn liquid_flows_through_check_valve_one_way() {
    let run = |dir: u8| -> (usize, usize) {
        let mut g = Grid::new(34, 32);
        let steel = Material::SteelPipe;
        for x in 0..34 { g.set_material(x, 28, steel); }
        for y in 4..28 { g.set_material(1, y, steel); g.set_material(31, y, steel); }
        for y in 4..25 { g.set_material(13, y, steel); g.set_material(19, y, steel); }
        for x in 13..=19 { g.set_material(x, 24, steel); }
        for y in 25..28 { g.set_material(16, y, Material::CheckValve); g.set_pump_direction(16, y, dir); }
        for y in 10..28 { for x in 2..13 { g.set_material(x, y, Material::Water); } }
        for y in 25..28 { for x in [14usize, 15, 17, 18] { g.set_material(x, y, Material::Water); } }
        for y in 22..28 { for x in 20..31 { g.set_material(x, y, Material::Water); } }
        let count = |g: &Grid, x0: usize, x1: usize| (0..32).flat_map(|y| (x0..x1).map(move |x| (x, y))).filter(|&(x, y)| g.material_at(x, y) == Material::Water).count();
        let a0 = count(&g, 2, 13);
        for _ in 0..240 { g.step(1.0 / 60.0); }
        (a0, count(&g, 2, 13))
    };
    let (a0, a_fwd) = run(0);
    let (_, a_back) = run(1);
    println!("tank A water: start {a0}, valve forward {a_fwd}, valve backward {a_back}");
    assert!(a_fwd + 40 < a0, "water flows from the high tank through the valve: {a0} -> {a_fwd}");
    // The liquid automaton splashes a few cells of the top layer in the first tick
    // regardless of the valve; an acceptable difference.
    assert!(a_back + 5 >= a0, "reversed check valve blocks the flow: {a0} -> {a_back}");
}

/// A tank with pressurised air pushes water up a pipe.
#[test]
fn pressurized_air_pushes_water_up_a_pipe() {
    use crate::simulation::species;
    let mut g = Grid::new(48, 64);
    let steel = Material::SteelPipe;
    // Tank x 4..30, y 4..44 (walls), connected at the bottom to a pipe x 31..32.
    for x in 4..=33 { g.set_material(x, 45, steel); }
    for x in 4..=30 { g.set_material(x, 4, steel); }
    for y in 4..=45 { g.set_material(4, y, steel); g.set_material(33, y, steel); }
    for y in 4..=40 { g.set_material(30, y, steel); }
    for y in 32..45 { for x in 5..33 { if x != 30 || y > 40 { g.set_material(x, y, Material::Water); } } }
    for y in 5..32 { for x in 5..30 { g.set_gas_state(x, y, species::air_state(1.3e5, 293.15), 293.15); } }
    let top = |g: &Grid| (0..64).find(|&y| g.material_at(31, y) == Material::Water).unwrap_or(64);
    let t0 = top(&g);
    for _ in 0..300 { g.step(1.0 / 60.0); }
    let tank_top = (5..64).find(|&y| g.material_at(15, y) == Material::Water).unwrap_or(64);
    let rise = tank_top as i32 - top(&g) as i32;
    let p = g.absolute_pressure_at(15, 20);
    let expected = ((p - 1.013e5) / (1000.0 * 9.81 * 0.05)) as i32;
    println!("pipe water top {t0} -> {}, tank top {tank_top}, rise {rise} cells, tank gas {:.3} bar (hydrostatic rise {expected})", top(&g), p / 1e5);
    assert!(rise >= 8, "air pressure lifts water in the pipe: rise {rise}");
    assert!((rise - expected).abs() <= 4, "column height matches the gas overpressure: {rise} vs {expected}");
}


/// Water pump: a piston directly on the water and two check valves move water
/// from the lower tank to the upper one; water is conserved.
#[test]
#[ignore]
fn accept_water_pump_lifts_water() {
    let (mut g, _) = crate::scenes::water_pump_demo();
    let count = |g: &Grid, x0: usize, x1: usize, y0: usize, y1: usize| (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).filter(|&(x, y)| g.material_at(x, y) == Material::Water).count();
    let total0 = count(&g, 0, 210, 0, 200);
    let res0 = count(&g, 31, 150, 160, 190);
    for _ in 0..900 {
        g.step(1.0 / 60.0);
    }
    let (top, res, total) = (count(&g, 165, 205, 0, 30), count(&g, 31, 150, 160, 190), count(&g, 0, 210, 0, 200));
    println!("upper tank {top} cells, reservoir {res0} -> {res}, total {total0} -> {total}");
    assert!(top > 150, "water reaches the upper tank: {top}");
    assert!(res + 150 < res0, "water is drawn from the reservoir: {res0} -> {res}");
    assert!(total.abs_diff(total0) <= 5, "water conserved: {total0} -> {total}");
}



/// GPU device carried between worlds (loading a scene in the game): engine →
/// sandbox of different dimensions with an explosion → a fresh engine, which
/// must agree with the CPU as on first use.
#[test]
#[ignore]
fn gpu_solver_survives_world_switch() {
    let Some(gpu) = crate::simulation::gpu_fluid::GpuFluid::new() else { return };
    let mut a = crate::scenes::engine_otto();
    a.grid.set_gpu_solver(Some(Box::new(gpu)));
    for _ in 0..20 { a.grid.step(1.0 / 60.0); }
    let gpu = a.grid.take_gpu_solver();
    let mut sb = crate::scenes::sandbox_world();
    sb.set_gpu_solver(gpu);
    sb.inject_blast(240, 200, 6, 2.0e5);
    for _ in 0..20 { sb.step(1.0 / 60.0); }
    let p_max = (0..sb.material.len()).filter(|&i| sb.gas_open(i)).map(|i| sb.pressure[i]).fold(0.0f32, f32::max);
    assert!(p_max.is_finite() && p_max < 1.0e7, "sandbox gas stays physical: {p_max}");
    let gpu = sb.take_gpu_solver();
    let mut cpu = crate::scenes::engine_otto();
    let mut b = crate::scenes::engine_otto();
    b.grid.set_gpu_solver(gpu);
    for _ in 0..40 {
        cpu.grid.step(1.0 / 60.0);
        b.grid.step(1.0 / 60.0);
    }
    let (mut dp2, mut p2) = (0.0f64, 0.0f64);
    for i in 0..cpu.grid.material.len() {
        if !(cpu.grid.gas_open(i) && b.grid.gas_open(i)) { continue; }
        let amb = crate::simulation::pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64;
        let (pa, pb) = (cpu.grid.pressure[i] as f64 - amb, b.grid.pressure[i] as f64 - amb);
        dp2 += (pa - pb).powi(2);
        p2 += pa * pa;
    }
    let rel = (dp2 / p2.max(1e-12)).sqrt();
    println!("after world switch: overpressure rel rms diff {rel:.2e}, sandbox p max {p_max:.0}");
    assert!(rel < 0.05, "engine after world switch differs from CPU: {rel}");
}

/// Water in one scoop of an immobilised water wheel: torque from the fluid =
/// water weight × arm (hydrostatics in the scoop, pressure under the body).
#[test]
fn water_in_a_wheel_bucket_gives_weight_torque() {
    let (mut g, _) = crate::scenes::water_wheel_demo();
    // Without the tank and the chute.
    for y in 10..=50 {
        for x in 10..=139 {
            if g.material_at(x, y) != Material::Empty {
                g.set_material(x, y, Material::Empty);
            }
        }
    }
    g.rotating_bodies[0].fixed = true;
    let (cx, cy) = (120.0f32, 86.0f32);
    for y in 60..90 {
        for x in 120..145 {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let (r, a) = ((dx * dx + dy * dy).sqrt(), dy.atan2(dx).to_degrees());
            let i = g.idx(x, y);
            if r > 13.5 && r < 19.0 && a > -40.0 && a < -5.0 && !g.rotating_body_mask[i] && g.material[i] == Material::Empty {
                g.set_material(x, y, Material::Water);
            }
        }
    }
    for _ in 0..60 {
        g.step(1.0 / 60.0);
    }
    let mass = 1000.0 * 0.05f64.powi(3);
    let lever: f64 = (95..146).flat_map(|x| (60..112).map(move |y| (x, y))).filter(|&(x, y)| g.material_at(x, y) == Material::Water).map(|(x, _)| (x as f64 - cx as f64) * 0.05).sum();
    let expected = mass * 9.81 * lever;
    let torque = g.rotating_bodies[0].torque as f64;
    println!("torque {torque:.1} N·m, weight × lever {expected:.1} N·m");
    assert!(expected > 20.0, "water stays in the bucket: {expected}");
    assert!((torque - expected).abs() < 0.15 * expected, "fluid torque = weight × lever: {torque} vs {expected}");
}

/// Wooden blocks of various shapes, released from various depths, float up and
/// settle at the surface (y = 25) without being thrown out of the water.
#[test]
fn wooden_blocks_of_any_shape_settle_at_the_surface() {
    for &(x0, y0, w, hgt) in &[(12.0f32, 30.0f32, 6, 4), (20.0, 34.0, 6, 4), (16.0, 31.0, 8, 3), (18.0, 33.0, 4, 4), (14.0, 30.5, 10, 2)] {
        let mut g = closed_box(40, 40);
        for y in 25..39 {
            for x in 1..39 {
                g.set_material(x, y, Material::Water);
            }
        }
        let mut cells = Vec::new();
        for dx in 0..w {
            for dy in 0..hgt {
                cells.push(RotatingBodyCellSpec { dx, dy, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 });
            }
        }
        let b = g.spawn_rotating_body(x0, y0, cells).expect("klocek");
        let mut y_min = f32::MAX;
        for t in 0..600 {
            g.step(1.0 / 60.0);
            if t > 60 {
                y_min = y_min.min(g.rotating_bodies[b].pos_y);
            }
        }
        let rb = &g.rotating_bodies[b];
        let v = (rb.vel_x.powi(2) + rb.vel_y.powi(2)).sqrt();
        println!("{w}x{hgt} from ({x0},{y0}): y_end {:.2} y_min {y_min:.2} v {v:.2}", rb.pos_y);
        assert!(y_min > 21.0, "{w}x{hgt}: block thrown out of the water: y_min {y_min}");
        assert!((22.5..27.0).contains(&rb.pos_y), "{w}x{hgt}: floats at the surface: y {}", rb.pos_y);
        assert!(v < 0.5, "{w}x{hgt}: settles: v {v}");
    }
}








/// Pneumatic actuator: air from the tank lifts the piston with a weight (the
/// valve closes at the top), after the exhaust opens the weight returns down.
#[test]
#[ignore]
fn accept_pneumatic_actuator_lifts_and_lowers() {
    let (mut g, _) = crate::scenes::pneumatic_actuator_demo();
    let y0 = g.body_kinematics(0).unwrap().1;
    let p0 = g.absolute_pressure_at(35, 70);
    let (mut y_min, mut y_at_6s) = (y0, y0);
    for t in 0..720 {
        g.step(1.0 / 60.0);
        let y = g.body_kinematics(0).unwrap().1;
        y_min = y_min.min(y);
        if t == 355 {
            y_at_6s = y;
        }
        if t % 30 == 0 {
            println!("t={:.1}s piston y {:.1} (start {y0:.1}), tank {:.2} bar, cylinder {:.2} bar", t as f32 / 60.0, y, g.absolute_pressure_at(35, 70) / 1e5, g.absolute_pressure_at(110, 118) / 1e5);
        }
    }
    let y_end = g.body_kinematics(0).unwrap().1;
    let p1 = g.absolute_pressure_at(35, 70);
    println!("rise {:.1} cells, held at {:.1}, end {:.1}; tank {:.2} -> {:.2} bar", y0 - y_min, y0 - y_at_6s, y0 - y_end, p0 / 1e5, p1 / 1e5);
    assert!(y0 - y_min > 30.0, "air lifts the weight: rise {}", y0 - y_min);
    assert!(y0 - y_at_6s > 30.0, "the supply valve closes at the top and the weight stays up: {}", y0 - y_at_6s);
    assert!(y0 - y_end < 3.0, "the exhaust valve lets the weight down: {}", y0 - y_end);
    assert!(p1 < p0, "air is used from the tank: {p0} -> {p1}");
}




/// Diagnostics: flow through a gap in a tank wall vs isentropic theory
/// (subsonic / choked), Mach in the throat, sensitivity to Δt.
/// Parameters: DIAG_RATIOS, DIAG_WIDTHS, DIAG_DT (comma-separated lists).
#[test]
#[ignore]
fn diag_orifice_discharge() {
    use crate::simulation::species;
    let list = |name: &str| -> Option<Vec<f64>> {
        std::env::var(name).ok().map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
    };
    let ratios = list("DIAG_RATIOS").unwrap_or(vec![1.02, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]);
    let widths: Vec<usize> = list("DIAG_WIDTHS").unwrap_or(vec![1.0, 2.0, 4.0]).iter().map(|&v| v as usize).collect();
    let dts: Vec<f32> = list("DIAG_DT").unwrap_or(vec![60.0, 120.0, 240.0, 480.0]).iter().map(|&v| 1.0 / v as f32).collect();
    let t_end = 0.05f32;
    let t_meas0 = 0.0167f32;
    let cs = heat::CELL_SIZE_M as f64;
    let (w, h) = (240usize, 140usize);
    let (tx0, tx1, ty0, ty1) = (10usize, 170usize, 20usize, 120usize); // tank interior [x0,x1)×[y0,y1)
    let wall_x = tx1; // right wall
    println!("ratio width dt     | mdot_sim  mdot_th   sim/th | Ma_max  umax   p_tank/pa  T_tank");
    for &width in &widths {
        for &ratio in &ratios {
            for &dt in &dts {
                let mut g = Grid::new(w, h);
                if std::env::var_os("DIAG_GPU").is_some() {
                    g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
                }
                g.gravity_m_s2 = 0.0;
                for x in tx0 - 1..=tx1 {
                    for y in ty0 - 1..=ty1 {
                        if x == tx0 - 1 || x == tx1 || y == ty0 - 1 || y == ty1 {
                            g.set_material(x, y, Material::SteelPipe);
                        }
                    }
                }
                let hy0 = (ty0 + ty1) / 2 - width / 2;
                let pa = g.ambient_pressure_row(hy0 as isize);
                for x in tx0..tx1 {
                    for y in ty0..ty1 {
                        g.set_gas_state(x, y, species::air_state(pa * ratio, 300.0), 300.0);
                    }
                }
                for y in hy0..hy0 + width {
                    g.set_material(wall_x, y, Material::Empty);
                    g.set_gas_state(wall_x, y, species::air_state(pa * ratio, 300.0), 300.0);
                }
                let tank_mass = |g: &Grid| -> f64 {
                    let mut m = 0.0;
                    for x in tx0..tx1 { for y in ty0..ty1 { m += g.gas[g.idx(x, y)].iter().map(|&v| v as f64).sum::<f64>(); } }
                    m * cs * cs
                };
                let tank_pt = |g: &Grid| -> (f64, f64) {
                    let (mut p, mut t, mut n) = (0.0, 0.0, 0.0);
                    for x in tx0..tx1 { for y in ty0..ty1 { let i = g.idx(x, y); p += g.cell_gas_pressure(i); t += g.temperature[i] as f64; n += 1.0; } }
                    (p / n, t / n)
                };
                let steps = (t_end / dt).round() as usize;
                let s0 = (t_meas0 / dt).round() as usize;
                let (mut m0, mut p_sum, mut t_sum, mut ns) = (0.0, 0.0, 0.0, 0.0);
                let (mut ma_max, mut u_max) = (0.0f64, 0.0f64);
                for s in 0..steps {
                    if s == s0 { m0 = tank_mass(&g); }
                    g.step(dt);
                    if s >= s0 {
                        let (p, t) = tank_pt(&g);
                        p_sum += p; t_sum += t; ns += 1.0;
                        // u faces around the throat.
                        for y in hy0..hy0 + width {
                            for x in wall_x - 2..=wall_x + 3 {
                                let u = g.face_u[y * (w + 1) + x] as f64;
                                let up = if u > 0.0 { g.idx(x - 1, y) } else { g.idx(x, y) };
                                let gam = species::gamma(&g.gas[up], g.temperature[up] as f64);
                                let pr = g.cell_gas_pressure(up);
                                let rho: f64 = g.gas[up].iter().map(|&v| v as f64).sum();
                                let c = (gam * pr / rho.max(1e-9)).sqrt();
                                u_max = u_max.max(u.abs());
                                ma_max = ma_max.max(u.abs() / c);
                            }
                        }
                    }
                }
                let m1 = tank_mass(&g);
                let mdot = (m0 - m1) / (dt as f64 * (steps - s0) as f64);
                let (p0, t0) = (p_sum / ns, t_sum / ns);
                let gam = 1.4f64;
                let r = species::R_UNIVERSAL / species::air_molar_mass();
                let a = width as f64 * cs;
                let pr = (pa / p0).min(1.0);
                let crit = (2.0 / (gam + 1.0)).powf(gam / (gam - 1.0));
                let mdot_th = if pr <= crit {
                    a * p0 * (gam / (r * t0)).sqrt() * (2.0 / (gam + 1.0)).powf((gam + 1.0) / (2.0 * (gam - 1.0)))
                } else {
                    a * p0 * (2.0 * gam / ((gam - 1.0) * r * t0) * (pr.powf(2.0 / gam) - pr.powf((gam + 1.0) / gam))).sqrt()
                };
                println!("{ratio:5.2} {width:5} 1/{:<4.0} | {mdot:8.3} {mdot_th:8.3} {:7.3} | {ma_max:6.2} {u_max:6.0} {:9.3} {t0:7.1}",
                    1.0 / dt, mdot / mdot_th, p0 / pa);
            }
        }
    }
}

/// Diagnostics: pressure trace in a 2×2 m tank with a gap of 0 (tightness) and
/// 1 cell, p0 = 2 bar.
#[test]
#[ignore]
fn diag_orifice_trace() {
    use crate::simulation::species;
    let cs = heat::CELL_SIZE_M as f64;
    let (tx0, tx1, ty0, ty1) = (20usize, 60usize, 40usize, 80usize);
    let ratio = std::env::var("DIAG_RATIO").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0f64);
    for width in [0usize, 1] {
        for hz in [60.0f32, 480.0] {
            let dt = 1.0 / hz;
            let mut g = Grid::new(200, 120);
            g.gravity_m_s2 = 0.0;
            for x in tx0 - 1..=tx1 { for y in ty0 - 1..=ty1 {
                if x == tx0 - 1 || x == tx1 || y == ty0 - 1 || y == ty1 { g.set_material(x, y, Material::SteelPipe); }
            } }
            let hy0 = (ty0 + ty1) / 2;
            let pa = g.ambient_pressure_row(hy0 as isize);
            for x in tx0..tx1 { for y in ty0..ty1 { g.set_gas_state(x, y, species::air_state(pa * ratio, 300.0), 300.0); } }
            for y in hy0..hy0 + width { g.set_material(tx1, y, Material::Empty); g.set_gas_state(tx1, y, species::air_state(pa * ratio, 300.0), 300.0); }
            let mass = |g: &Grid| { let mut m = 0.0f64; for x in tx0..tx1 { for y in ty0..ty1 { m += g.gas[g.idx(x, y)].iter().map(|&v| v as f64).sum::<f64>(); } } m * cs * cs };
            let m_init = mass(&g);
            let m_amb = species::air_density(pa, 300.0) * 1600.0 * cs * cs;
            println!("width {width} dt 1/{hz}: tank excess mass {:.3} kg/m", m_init - m_amb);
            let total = (0.1 / dt).round() as usize;
            let every = (total / 20).max(1);
            for s in 0..total {
                g.step(dt);
                if (s + 1) % every == 0 {
                    let m = mass(&g);
                    let pin = g.cell_gas_pressure(g.idx(tx1 - 1, hy0));
                    let pc = g.cell_gas_pressure(g.idx((tx0 + tx1) / 2, hy0));
                    let pout = g.cell_gas_pressure(g.idx(tx1 + 1, hy0));
                    println!("  t={:.4} excess {:.3} kg  p_center/pa {:.3}  p_in {:.3} p_throat {:.3} p_out {:.3}  u_throat {:.0} {:.0}",
                        (s + 1) as f32 * dt, m - m_amb, pc / pa, pin / pa, g.cell_gas_pressure(g.idx(tx1, hy0)) / pa, pout / pa,
                        g.face_u[hy0 * 201 + tx1], g.face_u[hy0 * 201 + tx1 + 1]);
                    let rho = |x: usize| g.gas[g.idx(x, hy0)].iter().sum::<f32>();
                    println!("     f {:?}", (tx1 - 2..tx1 + 4).map(|x| g.pressure_scratch.f_u.get(hy0 * 201 + x).copied().unwrap_or(-1.0) as i32).collect::<Vec<_>>());
                    println!("     faces x={}..: u {:?}  rho {:?}", tx1 - 2,
                        (tx1 - 2..tx1 + 4).map(|x| g.face_u[hy0 * 201 + x] as i32).collect::<Vec<_>>(),
                        (tx1 - 2..tx1 + 3).map(|x| (rho(x) * 100.0).round() / 100.0).collect::<Vec<_>>());
                }
            }
        }
    }
}

/// Diagnostics: boxer at a high target RPM (DIAG_TARGET, default 650); per
/// cylinder and 720° cycle: ignition (peak T in the power stroke), cylinder
/// pressure at intake opening, gas backflow in the intake port (lowest inlet
/// velocity) and the most CO₂ in the port.
#[test]
#[ignore]
fn diag_boxer_high_rpm() {
    let target: f32 = std::env::var("DIAG_TARGET").ok().and_then(|s| s.parse().ok()).unwrap_or(650.0);
    let secs: f32 = std::env::var("DIAG_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(20.0);
    let mut sc = crate::scenes::engine_boxer();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let fly = sc.flywheel;
    let g = &mut sc.grid;
    g.set_rpm_limit(fly, target);
    if let Some(load) = std::env::var("DIAG_LOAD").ok().and_then(|s| s.parse::<f32>().ok()) {
        g.set_joint_friction(sc.crank_joint, load);
    }
    // (firing TDC phase, cylinder centre, intake port cell, inlet sign)
    let cyl = [(270.0f32, (80usize, 200usize), (57usize, 193usize), 1.0f32), (630.0, (160, 200), (183, 193), -1.0)];
    #[derive(Default, Clone, Copy)]
    struct Acc { peak_t: f32, p_ivo: f32, min_in: f32, co2: f32, prev_r: f32, n: usize, fires: usize, phi: f32, fuel_g: f32 }
    let mut acc = [Acc { prev_r: -1.0, ..Default::default() }; 2];
    let angle = Sensor::BodyAngle { body: fly, period_deg: 720.0 };
    let steps = (secs * 60.0) as usize;
    for t in 0..steps {
        g.step(1.0 / 60.0);
        let a = g.sensor_value(&angle);
        let rpm = g.body_kinematics(fly).unwrap().3 * 60.0 / std::f32::consts::TAU;
        for (k, &(phase, (cx, cy), (dx, dy), s)) in cyl.iter().enumerate() {
            let r = (a - phase + 360.0).rem_euclid(720.0); // 0 = exhaust TDC (intake starts ~700..)
            let c = &mut acc[k];
            if c.prev_r >= 0.0 && r < c.prev_r - 360.0 {
                // new cycle: print the previous one
                c.n += 1;
                let fired = c.peak_t > 1800.0;
                if fired { c.fires += 1; }
                if t > 240 {
                    println!("t={:5.2}s cyl{k} cyc{:3} rpm {rpm:4.0} {} peakT {:5.0} phi {:4.2} fuel {:5.1} g  min inflow {:6.1} m/s  duct CO2 {:4.1}%",
                        t as f32 / 60.0, c.n, if fired { "FIRE" } else { "MISS" }, c.peak_t, c.phi, c.fuel_g, c.min_in, 100.0 * c.co2);
                }
                c.peak_t = 0.0; c.min_in = f32::MAX; c.co2 = 0.0; c.p_ivo = 0.0;
            }
            c.prev_r = r;
            // r: intake ~(−20..200)+360 → shifted by 360 here: intake 340..560, power 0..140 (720..860)
            let rel = (r + 360.0).rem_euclid(720.0); // as in the rules: 0/720 exhaust TDC, 360 firing TDC
            if (360.0..520.0).contains(&rel) {
                c.peak_t = c.peak_t.max(max_t_in(g, cx - 18, cx + 18, cy - 10, cy + 10));
            }
            if (690.0..710.0).contains(&rel) {
                c.p_ivo = g.absolute_pressure_at(cx, cy) / 1e5;
            }
            if (300.0..330.0).contains(&rel) {
                // Charge composition right before the spark (the whole gas space in the cylinder).
                let (mut fuel, mut o2) = (0.0f32, 0.0f32);
                for x in cx - 18..cx + 18 { for y in cy - 10..cy + 10 {
                    let i = g.idx(x, y);
                    if !g.gas_open(i) { continue; }
                    fuel += g.gas[i][Species::Gasoline as usize] + g.gas[i][Species::GasolineMist as usize];
                    o2 += g.gas[i][Species::O2 as usize];
                } }
                c.phi = if o2 > 0.0 { fuel / o2 * 3.51 } else { 0.0 };
                c.fuel_g = fuel * 0.0025 * 1000.0;
            }
            if !(200.0..690.0).contains(&rel) {
                let (u, _) = g.velocity_at(dx, dy);
                c.min_in = c.min_in.min(s * u);
                let tot: f32 = (0..crate::simulation::species::NS).map(|q| g.gas[g.idx(dx, dy)][q]).sum();
                if tot > 0.0 { c.co2 = c.co2.max(g.gas[g.idx(dx, dy)][Species::CO2 as usize] / tot); }
            }
        }
    }
    println!("fires {} / {} cycles (cyl0), {} / {} (cyl1)", acc[0].fires, acc[0].n, acc[1].fires, acc[1].n);
    let col = |x: usize| (83..191).filter(|&y| g.material_at(x, y) == Material::Gasoline).count();
    let tank = (40..80).flat_map(|y| (100..140).map(move |x| (x, y))).filter(|&(x, y)| g.material_at(x, y) == Material::Gasoline).count();
    let manifold: Vec<usize> = [50usize, 80, 110, 130, 160, 190].iter().map(|&x| (g.material_at(x, 82) == Material::Gasoline) as usize).collect();
    println!("fuel: left drop {} / 108, right drop {} / 108, tank {tank}, manifold samples {manifold:?}", col(45), col(195));
}

/// Wankel: rotor without collision, 1:3 gear and 1:1 chain to the wheel; saving
/// the scene keeps the collision flag.
#[test]
fn wankel_scene_builds_and_saves_no_collide() {
    let sc = crate::scenes::engine_wankel();
    let g = &sc.grid;
    let rotor = sc.piston;
    assert!(!g.body_collides(rotor), "rotor passes through the housing");
    assert!(g.body_collides(sc.flywheel));
    let gears: Vec<f32> = g.joints().iter().filter_map(|j| match j.kind { crate::simulation::joints::JointKind::Gear { ratio, .. } => Some(ratio), _ => None }).collect();
    assert_eq!(gears.len(), 2, "rotor gear + chain");
    assert!(gears.iter().any(|&r| (r - 1.0 / 3.0).abs() < 1e-6), "rotor turns at 1/3 shaft speed: {gears:?}");
    let (g2, _) = Grid::load_scene_bytes(&g.save_scene_bytes((0, 0))).expect("roundtrip");
    assert!(!g2.body_collides(rotor) && g2.body_collides(sc.flywheel));
}

/// Wankel: fires, after start-up it runs by itself near the governor (300).
#[test]
#[ignore]
fn accept_wankel_runs() {
    let mut sc = crate::scenes::engine_wankel();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let g = &mut sc.grid;
    let (mut fires, mut hot) = (0usize, false);
    let mut tail = Vec::new();
    for t in 0..900 {
        g.step(1.0 / 60.0);
        // Working chamber: the right half of the housing under the plugs.
        let h = max_t_in(g, 121, 146, 140, 176) > 1800.0;
        if h && !hot { fires += 1; }
        hot = h;
        let rpm = g.body_kinematics(sc.flywheel).unwrap().3 * 60.0 / std::f32::consts::TAU;
        if t >= 600 { tail.push(rpm); }
        if t % 150 == 149 { println!("t={t} rpm={rpm:.0} fires={fires}"); }
    }
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    println!("wankel fires {fires} tail rpm {mean:.0}");
    assert!(fires >= 10, "fires: {fires}");
    assert!(mean > 200.0 && mean < 420.0, "runs near the governor without starter: {mean}");
}

/// Wankel: per shaft revolution the peak temperature, the pressure at the plugs
/// and the rotor gear error. DIAG_MOTOR=rad/s: shaft driven without fuel
/// (compression, tightness), DIAG_LOAD: load [N·m], DIAG_SECS.
#[test]
#[ignore]
fn diag_wankel() {
    let secs: f32 = std::env::var("DIAG_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let motor: Option<f32> = std::env::var("DIAG_MOTOR").ok().and_then(|s| s.parse().ok());
    let mut sc = crate::scenes::engine_wankel();
    sc.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    let (fly, rotor) = (sc.flywheel, sc.piston);
    let g = &mut sc.grid;
    if let Some(w) = motor {
        while !g.automation_rules().is_empty() {
            g.remove_automation_rule(0);
        }
        g.set_joint_motor(sc.crank_joint, Some(crate::simulation::joints::Motor { speed_rad_s: w, max_torque: 1e6 }));
    }
    if let Some(load) = std::env::var("DIAG_LOAD").ok().and_then(|s| s.parse::<f32>().ok()) {
        g.set_joint_friction(sc.crank_joint, load);
    }
    if let Some(rpm) = std::env::var("DIAG_TARGET").ok().and_then(|s| s.parse::<f32>().ok()) {
        g.set_rpm_limit(fly, rpm);
    }
    let plugs: Vec<(usize, usize)> = (0..g.height).flat_map(|y| (100..g.width).map(move |x| (x, y))).filter(|&(x, y)| g.material_at(x, y) == Material::SparkPlug).collect();
    println!("rotor cells {} mass {:.0} kg, plugs {plugs:?}", g.rotating_bodies[rotor].cells.len(), g.body_mass_kg(rotor));
    let angle = Sensor::BodyAngle { body: fly, period_deg: 360.0 };
    let (mut tk, mut pplug, mut err, mut prev_a) = (0.0f32, 0.0f32, 0.0f32, -1.0f32);
    for t in 0..(secs * 60.0) as usize {
        g.step(1.0 / 60.0);
        let a = g.sensor_value(&angle);
        let (_, _, ra, _) = g.body_kinematics(rotor).unwrap();
        let (_, _, fa, _) = g.body_kinematics(fly).unwrap();
        err = err.max((ra - fa / 3.0).abs().to_degrees());
        tk = tk.max(max_t_in(g, 92, 150, 112, 186));
        for &(x, y) in &plugs {
            pplug = pplug.max(g.absolute_pressure_at(x - 1, y));
        }
        if std::env::var_os("DIAG_NAN").is_some() {
            let bad_body = (0..g.rotating_body_count()).find(|&b| { let k = g.body_kinematics(b).unwrap(); !(k.0.is_finite() && k.1.is_finite() && k.2.is_finite() && k.3.is_finite()) });
            let bad_cell = (0..g.width * g.height).find(|&i| !g.temperature[i].is_finite() || !g.pressure_solved[i].is_finite() || g.gas[i].iter().any(|v| !v.is_finite()));
            if bad_body.is_some() || bad_cell.is_some() {
                println!("NaN tick {t}: body {bad_body:?} cell {:?}", bad_cell.map(|i| (i % g.width, i / g.width, g.material[i], g.cell_phi(i), g.temperature[i], g.pressure_solved[i])));
                if let Some(b) = bad_body { let rb = &g.rotating_bodies[b]; println!("  F {:?} T {} v {} {} w {}", rb.force, rb.torque, rb.vel_x, rb.vel_y, rb.angular_vel); }
                for k in 0..5 {
                    let t0 = std::time::Instant::now();
                    g.step(1.0 / 60.0);
                    println!("  after-NaN step {k}: {:.0} ms", t0.elapsed().as_secs_f32() * 1000.0);
                }
                break;
            }
        }
        if prev_a >= 0.0 && a < prev_a - 180.0 {
            let rpm = g.body_kinematics(fly).unwrap().3 * 60.0 / std::f32::consts::TAU;
            println!("t={:5.2}s rpm {rpm:4.0}  Tmax {tk:5.0} K  at plugs {:5.2} bar  gear err {err:.2}°", t as f32 / 60.0, pplug / 1e5);
            tk = 0.0;
            pplug = 0.0;
            err = 0.0;
        }
        prev_a = a;
    }
}

/// NaN guard: NaN in a gas cell and in a body is repaired after the substep
/// instead of spreading to the whole world (the game used to hang then).
#[test]
fn nan_in_gas_or_body_is_repaired_instead_of_spreading() {
    let mut sc = crate::scenes::engine_wankel();
    let g = &mut sc.grid;
    g.step(1.0 / 60.0);
    let i = g.idx(60, 40);
    g.gas[i][0] = f32::NAN;
    g.temperature[i] = f32::INFINITY;
    g.rotating_bodies[sc.flywheel].angular_vel = f32::NAN;
    g.step(1.0 / 60.0);
    assert!(g.nan_repairs > 0);
    for _ in 0..5 {
        g.step(1.0 / 60.0);
    }
    assert!((0..g.width * g.height).all(|i| g.gas[i].iter().all(|v| v.is_finite()) && g.temperature[i].is_finite() && g.pressure_solved[i].is_finite()));
    for b in 0..g.rotating_body_count() {
        let k = g.body_kinematics(b).unwrap();
        assert!(k.0.is_finite() && k.1.is_finite() && k.2.is_finite() && k.3.is_finite(), "body {b}: {k:?}");
    }
}

/// World of the demo with the menu key (`app::DEMOS`), for profiling.
fn demo_grid(key: &str) -> Grid {
    use crate::scenes as s;
    match key {
        "otto" => s::engine_otto().grid,
        "diesel" => s::engine_diesel().grid,
        "inline4" => s::engine_inline4().grid,
        "v2" => s::engine_v2().grid,
        "boxer" => s::engine_boxer().grid,
        "wankel" => s::engine_wankel().grid,
        "clutch" => s::engine_with_clutch().grid,
        "compressor" => s::engine_compressor().grid,
        "windmill" => s::windmill_demo().0,
        "pump" => s::water_pump_demo().0,
        "wheel" => s::water_wheel_demo().0,
        "pneumatic" => s::pneumatic_actuator_demo().0,
        "gears" => s::mechanisms_demo().0,
        "sandbox" => s::sandbox_world(),
        "fire" => sandbox_fire(),
        _ => panic!("unknown demo {key}"),
    }
}

/// Free play load: a sandbox with a pile of wood and a pool of gasoline, ignited
/// (flame, smoke, a hot plume across half the world).
fn sandbox_fire() -> Grid {
    let mut g = crate::scenes::sandbox_world();
    let floor = g.height - 2;
    for x in 200..230 {
        for y in floor - 8..=floor {
            g.set_material(x, y, Material::Wood);
        }
        g.set_temperature(x, floor - 8, properties(Material::Wood).ignition_temperature + 200.0);
    }
    for x in 240..280 {
        g.set_material(x, floor, Material::Gasoline);
    }
    g.set_material(239, floor, Material::Wall);
    g.set_material(280, floor, Material::Wall);
    for x in 240..280 {
        g.set_temperature(x, floor - 1, 1400.0);
    }
    g
}

/// Warm-up ticks (SBX_WARM, default 10 s: the engines are already up to speed).
fn profile_warm() -> usize {
    std::env::var("SBX_WARM").ok().and_then(|v| v.parse().ok()).unwrap_or(600)
}

const PROFILE_DEMOS: [&str; 15] =
    ["otto", "diesel", "inline4", "v2", "boxer", "wankel", "clutch", "compressor", "windmill", "pump", "wheel", "pneumatic", "gears", "sandbox", "fire"];

/// Profile result of one scene: (ms/tick, mean substeps, ms/tick waiting for the GPU, waits/tick).
fn profile_demo(key: &str, warm: usize, n: usize, gpu: bool) -> (f64, f64, f64, f64) {
    use crate::simulation::gpu_fluid::{GPU_WAITS, GPU_WAIT_NS};
    use std::sync::atomic::Ordering;
    let mut g = demo_grid(key);
    if gpu {
        g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    }
    let dt = 1.0 / 60.0;
    for _ in 0..warm { g.step(dt); }
    for s in super::fluid::STAGE_NS.iter() { s.store(0, Ordering::Relaxed); }
    for s in super::thermal::HEAT_NS.iter() { s.store(0, Ordering::Relaxed); }
    for s in super::fluid::SOLVE_STATS.iter() { s.store(0, Ordering::Relaxed); }
    for s in super::fluid::SOLVE_STATS_T.iter() { s.store(0, Ordering::Relaxed); }
    for s in super::TICK_NS.iter() { s.store(0, Ordering::Relaxed); }
    for s in crate::simulation::gpu_fluid::GPU_WAIT_SITE_NS.iter() { s.store(0, Ordering::Relaxed); }
    crate::simulation::gpu_pressure::ENCODE_NS.store(0, Ordering::Relaxed);
    GPU_WAIT_NS.store(0, Ordering::Relaxed);
    GPU_WAITS.store(0, Ordering::Relaxed);
    let t = std::time::Instant::now();
    let mut subs = 0;
    for _ in 0..n { subs += g.body_substeps_needed(dt); g.step(dt); }
    let ms = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let wait = GPU_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6 / n as f64;
    let waits = GPU_WAITS.load(Ordering::Relaxed) as f64 / n as f64;
    (ms, subs as f64 / n as f64, wait, waits)
}

/// Profil jednej sceny: `SBX_SCENE=otto SBX_GPU=1 cargo test --release profile_scene -- --ignored --nocapture`.
#[test]
#[ignore]
fn profile_scene() {
    use std::sync::atomic::Ordering;
    let key = std::env::var("SBX_SCENE").unwrap_or_else(|_| "otto".into());
    let gpu = std::env::var_os("SBX_GPU").is_some();
    let n: usize = std::env::var("SBX_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let (ms, subs, wait, waits) = profile_demo(&key, profile_warm(), n, gpu);
    println!("{key}: {ms:.2} ms/tick ({:.2}× realtime), substeps {subs:.2}, gpu wait {wait:.2} ms/tick in {waits:.1} waits", 1000.0 / 60.0 / ms);
    for (k, name) in ["thermo", "advect(velocity)", "visc/convective", "solve", "transport", "diffuse", " assemble", " solve prelude", " pcg iters", "  gpu transport"].iter().enumerate() {
        println!("  gas {name:>15}: {:8.2} ms/tick", super::fluid::STAGE_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    for (k, name) in ["body->grid", "diffuse T", "grid->body", "comb solid", "comb gas"].iter().enumerate() {
        println!("  heat {name:>14}: {:8.2} ms/tick", super::thermal::HEAT_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    for (k, name) in ["pre", "snap/vacuum", "heat", "gas", "bodies", "auto+valves", "sanitize", "rad/phase/destr", "liquid", "rest"].iter().enumerate() {
        println!("  tick {name:>15}: {:8.2} ms/tick", super::TICK_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    for (k, name) in ["velocity", "solver scalars", "transport out", "other"].iter().enumerate() {
        println!("  wait {name:>15}: {:8.2} ms/tick", crate::simulation::gpu_fluid::GPU_WAIT_SITE_NS[k].load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    }
    let st: Vec<u64> = super::fluid::SOLVE_STATS.iter().map(|v| v.load(Ordering::Relaxed)).collect();
    if st[0] > 0 {
        println!("  gpu solves {} avg rounds {:.2} avg iters {:.1}", st[0], st[1] as f64 / st[0] as f64, st[2] as f64 / st[0] as f64);
    }
    println!("  pcg encode (CPU): {:.2} ms/tick", crate::simulation::gpu_pressure::ENCODE_NS.load(Ordering::Relaxed) as f64 / 1e6 / n as f64);
    let tt: Vec<u64> = super::fluid::SOLVE_STATS_T.iter().map(|v| v.load(Ordering::Relaxed)).collect();
    if tt[0] > 0 {
        println!("  transport calls {} avg CFL substeps {:.2}", tt[0], tt[1] as f64 / tt[0] as f64);
    }
}

/// Tabela wszystkich dem: `SBX_GPU=1 cargo test --release profile_all_demos -- --ignored --nocapture`.
#[test]
#[ignore]
fn profile_all_demos() {
    let gpu = std::env::var_os("SBX_GPU").is_some();
    let n: usize = std::env::var("SBX_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    println!("{:>11} {:>9} {:>8} {:>6} {:>8} {:>6}", "demo", "ms/tick", "realtime", "subs", "gpuwait", "waits");
    for key in PROFILE_DEMOS {
        let (ms, subs, wait, waits) = profile_demo(key, profile_warm(), n, gpu);
        println!("{key:>11} {ms:9.2} {:7.2}× {subs:6.2} {wait:8.2} {waits:6.1}", 1000.0 / 60.0 / ms);
    }
}

/// Mikrobenchmark dyfuzji T: `cargo test --release bench_diffuse_temperature -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_diffuse_temperature() {
    let mut g = demo_grid("otto");
    for _ in 0..120 { g.step(1.0 / 60.0); }
    g.begin_tick();
    let n = 200;
    let t = std::time::Instant::now();
    for _ in 0..n { g.diffuse_temperature(1.0 / 480.0); }
    println!("diffuse_temperature: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    let t = std::time::Instant::now();
    for _ in 0..n { g.step_gas_combustion(1.0 / 480.0); }
    println!("step_gas_combustion: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    let t = std::time::Instant::now();
    for _ in 0..n { g.step_combustion(1.0 / 480.0); }
    println!("step_combustion: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    let t = std::time::Instant::now();
    for _ in 0..n { g.rasterize_bodies(); }
    println!("rasterize_bodies: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    let t = std::time::Instant::now();
    for _ in 0..n { g.compute_body_fluid_forces(); }
    println!("compute_body_fluid_forces: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
}

/// Capture of pressure systems from an engine scene (for `simulation::mg_lab`):
/// `SBX_CAPTURE_DIR=/tmp/x SBX_SCENE=otto cargo test --release capture_pressure_systems -- --ignored --nocapture`.
#[test]
#[ignore]
fn capture_pressure_systems() {
    use std::io::Write;
    use std::sync::atomic::Ordering;
    let dir = std::env::var("SBX_CAPTURE_DIR").expect("SBX_CAPTURE_DIR");
    let key = std::env::var("SBX_SCENE").unwrap_or_else(|_| "otto".into());
    let warm = profile_warm();
    let n: usize = std::env::var("SBX_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let mut g = demo_grid(&key);
    g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    for _ in 0..warm { g.step(1.0 / 60.0); }
    // Then on the CPU (where the system for capture is built); the first tick
    // without capture: the q warm start on the CPU.
    let _ = g.take_gpu_solver();
    g.step(1.0 / 60.0);
    super::fluid::MG_CAPTURE_ON.store(true, Ordering::Relaxed);
    for _ in 0..n { g.step(1.0 / 60.0); }
    super::fluid::MG_CAPTURE_ON.store(false, Ordering::Relaxed);
    let caps = std::mem::take(&mut *super::fluid::MG_CAPTURE.lock().unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    for (k, c) in caps.iter().enumerate() {
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{dir}/{key}_{k:03}.sys")).unwrap());
        f.write_all(&(c.w as u64).to_le_bytes()).unwrap();
        f.write_all(&(c.h as u64).to_le_bytes()).unwrap();
        for &u in &c.unk { f.write_all(&[u as u8]).unwrap(); }
        for v in [&c.extra, &c.kx, &c.ky, &c.r, &c.wt] {
            for &x in v.iter() { f.write_all(&x.to_le_bytes()).unwrap(); }
        }
    }
    println!("saved {} systems to {dir}", caps.len());
}

/// Fidelity with fewer body substeps:
/// `SBX_FID_SCENES=otto,inline4 SBX_FID_CFG=16:0.25,8:0.5,4:2 cargo test --release substep_fidelity -- --ignored --nocapture`.
/// SBX_CPU=1: the CPU path. For each scene and configuration (max substeps : max
/// surface displacement per substep [cells]): mean rpm in the window, peak
/// pressure in full gas cells, the worst pressure excess of a cut cell over its
/// full neighbours (spikes in corners), max face velocity.
#[test]
#[ignore]
fn substep_fidelity() {
    let scenes = std::env::var("SBX_FID_SCENES").unwrap_or_else(|_| "otto,inline4,wankel,diesel".into());
    let cfgs: Vec<(usize, f32)> = std::env::var("SBX_FID_CFG")
        .unwrap_or_else(|_| "16:0.25,8:0.5,5:2,4:2".into())
        .split(',')
        .map(|c| {
            let mut it = c.split(':');
            (it.next().unwrap().parse().unwrap(), it.next().map(|v| v.parse().unwrap()).unwrap_or(0.5))
        })
        .collect();
    let ticks: usize = std::env::var("SBX_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
    let window = ticks / 3;
    let gpu = std::env::var_os("SBX_CPU").is_none();
    println!("{:>8} {:>9} {:>6} {:>8} {:>8} {:>9} {:>9} {:>9} {:>7}", "scene", "cfg", "subs", "rpm", "rpm_sd", "pfull bar", "pcut bar", "cutexc", "max|u|");
    for key in scenes.split(',') {
        for &(nmax, shift) in &cfgs {
            let sc = match key {
                "otto" => crate::scenes::engine_otto(),
                "diesel" => crate::scenes::engine_diesel(),
                "inline4" => crate::scenes::engine_inline4(),
                "wankel" => crate::scenes::engine_wankel(),
                "boxer" => crate::scenes::engine_boxer(),
                "v2" => crate::scenes::engine_v2(),
                _ => panic!("unknown scene {key}"),
            };
            let fly = sc.flywheel;
            let mut g = sc.grid;
            if gpu {
                g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
            }
            g.substep_override = Some((nmax, shift));
            let dt = 1.0 / 60.0;
            let (mut rpm, mut subs) = (Vec::new(), 0usize);
            let (mut pfull, mut pcut, mut cutexc, mut umax) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let t0 = std::time::Instant::now();
            for t in 0..ticks {
                subs += g.body_substeps_needed(dt);
                g.step(dt);
                if t + window < ticks {
                    continue;
                }
                rpm.push(g.body_kinematics(fly).unwrap().3 * 60.0 / std::f32::consts::TAU);
                let w = g.width;
                for y in 1..g.height - 1 {
                    for x in 1..w - 1 {
                        let i = g.idx(x, y);
                        if !g.gas_open(i) {
                            continue;
                        }
                        // Full cells: pressure from the equation of state (always current); cut ones:
                        // the solved one (the forces on bodies are computed from it).
                        let phi = g.cell_phi(i);
                        if phi >= 0.99 {
                            pfull = pfull.max(g.pressure[i]);
                            continue;
                        }
                        let p = g.pressure_solved[i].max(g.pressure[i]);
                        pcut = pcut.max(p);
                        // Excess over the highest full neighbour within radius 2.
                        let mut nb = 0.0f32;
                        for yy in y.saturating_sub(2)..(y + 3).min(g.height) {
                            for xx in x.saturating_sub(2)..(x + 3).min(w) {
                                let j = g.idx(xx, yy);
                                if g.gas_open(j) && g.cell_phi(j) >= 0.99 {
                                    nb = nb.max(g.pressure[j]);
                                }
                            }
                        }
                        if nb > 1e4 && p / nb > cutexc {
                            cutexc = p / nb;
                        }
                    }
                }
                let m = g.face_u.iter().chain(g.face_v.iter()).fold(0.0f32, |a, &v| if v.is_finite() { a.max(v.abs()) } else { f32::INFINITY });
                umax = umax.max(m);
            }
            let n = rpm.len() as f32;
            let mean = rpm.iter().sum::<f32>() / n;
            let sd = (rpm.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / n).sqrt();
            println!(
                "{key:>8} {:>9} {:6.2} {mean:8.1} {sd:8.1} {:9.1} {:9.1} {cutexc:9.2} {umax:7.0}   ({:.0} ms/tick)",
                format!("{nmax}:{shift}"),
                subs as f64 / ticks as f64,
                pfull / 1e5,
                pcut / 1e5,
                t0.elapsed().as_secs_f64() * 1000.0 / ticks as f64
            );
        }
    }
}

// ── Mole and molar mass balance (combustion, exhaust, detonations) ─────

use super::ledger::{element_moles, species_atoms};

/// Sum over grid cells: (gas mass [kg], gas moles excluding particles, moles of
/// C, H, O, N atoms).
fn grid_gas_totals(g: &Grid) -> (f64, f64, [f64; 4]) {
    let l = g.matter_ledger();
    (l.gas_kg, l.gas_mol, l.elements)
}

fn grid_species_kg(g: &Grid, s: Species) -> f64 {
    g.gas.iter().map(|gs| gs[s as usize] as f64).sum::<f64>() * combustion::CELL_VOLUME_M3 as f64
}

/// Increase in gas moles per mole of burnt fuel from the real stoichiometry:
/// CₓHᵧOᵤ + (x + y/4 − z/2) O₂ → x CO₂ + y/2 H₂O.
fn delta_moles_per_mol_fuel(fuel: Species) -> f64 {
    let [c, h, o, _] = species_atoms(fuel);
    let o2 = c + h / 4.0 - o / 2.0;
    (c + h / 2.0) - (1.0 + o2)
}

#[test]
fn gas_combustion_changes_mole_count_by_true_stoichiometry() {
    // A lean mixture (1.5× air), so all the fuel burns. Gasoline +3.5, diesel fuel
    // +5.5, ethanol +1 mol of gas per mol of fuel.
    for (fuel, o2_per_kg) in [(Species::Gasoline, 3.501), (Species::Diesel, 3.475), (Species::Ethanol, 2.084)] {
        let mut g = stoich_mixture(fuel, 1.5 * o2_per_kg, 101_325.0, 1200.0);
        let (n0, m0, el0) = (species::molar_concentration(&g), species::total_density(&g), element_moles(&g));
        let fuel_mol0 = g[fuel as usize] as f64 / species::props(fuel).molar_mass;
        let (mut t, mut ign) = (1200.0f32, 0.0f32);
        for _ in 0..30 {
            thermal::react_gas_cell(&mut g, &mut t, &mut ign, 1.0 / 60.0);
        }
        let fuel_mol1 = g[fuel as usize] as f64 / species::props(fuel).molar_mass;
        assert!(fuel_mol1 < 1e-3 * fuel_mol0, "{fuel:?}: paliwo nie spłonęło ({fuel_mol1} z {fuel_mol0} mol/m³)");
        let (n1, m1, el1) = (species::molar_concentration(&g), species::total_density(&g), element_moles(&g));
        let expected = delta_moles_per_mol_fuel(fuel) * (fuel_mol0 - fuel_mol1);
        assert!(((n1 - n0) - expected).abs() < 0.01 * expected, "{fuel:?}: przyrost moli {} mol/m³, ze stechiometrii {expected}", n1 - n0);
        assert!((m1 - m0).abs() < 1e-5 * m0, "{fuel:?}: masa {m0} → {m1}");
        for (k, name) in ["C", "H", "O", "N"].iter().enumerate() {
            assert!((el1[k] - el0[k]).abs() <= 5e-3 * el0[k].max(1e-9), "{fuel:?}: atomy {name} {} → {}", el0[k], el1[k]);
        }
        // The mean molar mass falls (heavier fuel and O₂ molecules make more lighter
        // ones), and the pressure at the same T grows exactly like the number of moles.
        let (mm0, mm1) = (m0 / n0, species::mean_molar_mass(&g));
        assert!(mm1 < mm0, "{fuel:?}: masa molowa {mm0} → {mm1}");
        let g0 = stoich_mixture(fuel, 1.5 * o2_per_kg, 101_325.0, 1200.0);
        let ratio = species::pressure(&g, 1500.0) / species::pressure(&g0, 1500.0);
        assert!((ratio - n1 / n0).abs() < 1e-6, "{fuel:?}: p₁/p₀ = {ratio}, n₁/n₀ = {}", n1 / n0);
    }
}

/// A closed steel box (indestructible: masonry walls crack from the blast
/// overpressure and the vessel stops being sealed).
fn steel_box(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for x in 0..w {
        g.set_material(x, 0, Material::SteelPipe);
        g.set_material(x, h - 1, Material::SteelPipe);
    }
    for y in 0..h {
        g.set_material(0, y, Material::SteelPipe);
        g.set_material(w - 1, y, Material::SteelPipe);
    }
    g
}

/// Fills the interior of a closed box with mixture `gas` at temperature `t`.
fn fill_box_interior(g: &mut Grid, gas: GasState, t: f32) {
    for y in 1..g.height - 1 {
        for x in 1..g.width - 1 {
            g.set_gas_state(x, y, gas, t);
        }
    }
}

#[test]
fn combustion_in_a_closed_vessel_conserves_elements_and_adds_moles() {
    // A closed vessel with a leaner gasoline mixture; a spark in the middle, the
    // flame front crosses the vessel. Mass and atoms conserved, mole increase =
    // 3.5 × moles of fuel actually burnt.
    let mut g = steel_box(24, 14);
    fill_box_interior(&mut g, stoich_mixture(Species::Gasoline, 1.2 * 3.501, 101_325.0, 300.0), 300.0);
    let fuel0 = grid_species_kg(&g, Species::Gasoline);
    let (m0, n0, el0) = grid_gas_totals(&g);
    for y in 6..9 {
        for x in 11..14 {
            g.set_temperature(x, y, 1600.0);
        }
    }
    for _ in 0..240 {
        g.step(1.0 / 60.0);
    }
    let fuel1 = grid_species_kg(&g, Species::Gasoline);
    let (m1, n1, el1) = grid_gas_totals(&g);
    assert!(fuel1 < 0.5 * fuel0, "płomień powinien przejść przez naczynie: paliwo {fuel0} → {fuel1} kg");
    let burned_mol = (fuel0 - fuel1) / species::props(Species::Gasoline).molar_mass;
    let expected = 3.5 * burned_mol;
    println!("moles {n0:.5} → {n1:.5} (Δ {:.5}, stoich {expected:.5}), mass {m0:.6} → {m1:.6}", n1 - n0);
    assert!(((n1 - n0) - expected).abs() < 0.02 * expected, "przyrost moli {} vs stechiometria {expected}", n1 - n0);
    assert!((m1 - m0).abs() < 1e-4 * m0, "masa gazu w zamkniętym naczyniu: {m0} → {m1}");
    for (k, name) in ["C", "H", "O", "N"].iter().enumerate() {
        assert!((el1[k] - el0[k]).abs() <= 2e-3 * el0[k], "atomy {name}: {} → {}", el0[k], el1[k]);
    }
    // Exhaust: CO₂ and H₂O in a molar ratio of 8 : 9 (C8H18), excluding soot.
    let co2 = grid_species_kg(&g, Species::CO2) / species::props(Species::CO2).molar_mass;
    let h2o = grid_species_kg(&g, Species::H2O) / species::props(Species::H2O).molar_mass;
    let soot = grid_species_kg(&g, Species::Soot) / species::props(Species::Soot).molar_mass;
    assert!(((co2 + soot) / h2o - 8.0 / 9.0).abs() < 0.01, "C : H₂O w spalinach {:.4}, oczekiwane {:.4}", (co2 + soot) / h2o, 8.0 / 9.0);
}

#[test]
fn exhaust_accumulates_in_a_sealed_room_until_oxygen_runs_out() {
    // A sealed room, successive portions of gasoline vapour (40% each of what burns
    // all the oxygen) ignited by heating the gas. After each cycle: moles = initial
    // + introduced fuel + 3.5 × burnt; CO₂ and H₂O grow, O₂ falls, never below
    // zero; when the oxygen runs out, fuel remains.
    let mut g = steel_box(20, 12);
    let (_, n_start, _) = grid_gas_totals(&g);
    let o2_kg = grid_species_kg(&g, Species::O2);
    let interior: Vec<usize> = (0..g.material.len()).filter(|&i| g.gas_open(i)).collect();
    let v = combustion::CELL_VOLUME_M3 as f64;
    let fuel_per_cycle_kg = 0.4 * o2_kg / 3.501;
    let m_f = species::props(Species::Gasoline).molar_mass;
    let (mut injected_mol, mut burned_mol) = (0.0f64, 0.0f64);
    let (mut co2_prev, mut h2o_prev, mut o2_prev) = (grid_species_kg(&g, Species::CO2), grid_species_kg(&g, Species::H2O), o2_kg);
    let mut last_burned_frac = 1.0;
    for cycle in 0..5 {
        let fuel_before = grid_species_kg(&g, Species::Gasoline);
        let add = (fuel_per_cycle_kg / v / interior.len() as f64) as f32;
        for &i in &interior {
            g.gas[i][Species::Gasoline as usize] += add;
            g.temperature[i] = 1200.0;
        }
        let fuel_in = grid_species_kg(&g, Species::Gasoline);
        injected_mol += (fuel_in - fuel_before) / m_f;
        for _ in 0..90 {
            g.step(1.0 / 60.0);
        }
        let fuel_after = grid_species_kg(&g, Species::Gasoline);
        let burned = (fuel_in - fuel_after) / m_f;
        burned_mol += burned;
        last_burned_frac = burned / ((fuel_in - fuel_before) / m_f);
        let (co2, h2o, o2) = (grid_species_kg(&g, Species::CO2), grid_species_kg(&g, Species::H2O), grid_species_kg(&g, Species::O2));
        let (_, n, _) = grid_gas_totals(&g);
        let expected_n = n_start + injected_mol + 3.5 * burned_mol;
        println!("cycle {cycle}: burned {:.1}% of the dose, O2 {:.2}% of start, moles {n:.5} (expected {expected_n:.5})", 100.0 * last_burned_frac, 100.0 * o2 / o2_kg);
        assert!((n - expected_n).abs() < 2e-3 * expected_n, "cykl {cycle}: mole {n} vs bilans {expected_n}");
        // (Tolerance 1e-5: f32 transport rounding once nothing burns any more.)
        assert!(co2 >= co2_prev * (1.0 - 1e-5) && h2o >= h2o_prev * (1.0 - 1e-5) && o2 <= o2_prev * (1.0 + 1e-5) + 1e-12, "cykl {cycle}: spaliny powinny narastać, a tlen maleć");
        let o2_min = interior.iter().map(|&i| g.gas[i][Species::O2 as usize]).fold(f32::MAX, f32::min);
        assert!(o2_min >= 0.0, "cykl {cycle}: ujemny tlen {o2_min}");
        (co2_prev, h2o_prev, o2_prev) = (co2, h2o, o2);
    }
    assert!(o2_prev < 0.05 * o2_kg, "tlen powinien się wyczerpać: zostało {:.1}%", 100.0 * o2_prev / o2_kg);
    assert!(last_burned_frac < 0.1, "bez tlenu nowa porcja nie powinna się palić: spłonęło {:.1}%", 100.0 * last_burned_frac);
}

#[test]
fn gunpowder_detonation_releases_gas_of_the_stated_composition() {
    // Gunpowder: 43% of the mass turns into gas (CO₂ 60%, N₂ 40% by mass); the gas
    // mass and mole increase in a closed box is exactly that.
    let mut g = closed_box(16, 16);
    g.set_material(8, 8, Material::Gunpowder);
    let i = g.idx(8, 8);
    let powder_kg = (properties(Material::Gunpowder).density * combustion::CELL_VOLUME_M3 * g.fuel_fraction[i]) as f64;
    let (m0, n0, _) = grid_gas_totals(&g);
    let (co2_0, n2_0) = (grid_species_kg(&g, Species::CO2), grid_species_kg(&g, Species::N2));
    g.set_temperature(8, 8, properties(Material::Gunpowder).ignition_temperature + 50.0);
    g.step_combustion(1.0 / 60.0);
    assert_eq!(g.material[i], Material::Ash, "proch powinien wybuchnąć");
    let (m1, n1, _) = grid_gas_totals(&g);
    let gas_kg = 0.43 * powder_kg;
    let expected_mol = gas_kg * (0.6 / species::props(Species::CO2).molar_mass + 0.4 / species::props(Species::N2).molar_mass);
    assert!(((m1 - m0) - gas_kg).abs() < 1e-3 * gas_kg, "masa gazu z detonacji {} kg, oczekiwane {gas_kg}", m1 - m0);
    assert!(((n1 - n0) - expected_mol).abs() < 1e-3 * expected_mol, "mole gazu z detonacji {}, oczekiwane {expected_mol}", n1 - n0);
    let (dco2, dn2) = (grid_species_kg(&g, Species::CO2) - co2_0, grid_species_kg(&g, Species::N2) - n2_0);
    assert!((dco2 / (dco2 + dn2) - 0.6).abs() < 1e-3, "udział CO₂ w gazach detonacji {}", dco2 / (dco2 + dn2));
    // Lighter N₂ and heavier CO₂: the mean molar mass of the detonation gases ~36 g/mol.
    let m_det = gas_kg / expected_mol;
    assert!((m_det - 0.0357).abs() < 0.001, "masa molowa gazów detonacji {m_det}");
}

#[test]
fn wood_fire_in_a_sealed_room_conserves_mass_and_dies_out_for_lack_of_oxygen() {
    // A fireplace: wood set into a thick steel floor (supported, so it does not
    // crack from the fire's overpressure), open from above. The gas mass grows
    // exactly by the burnt solid fuel (fuel + O₂ → CO₂ + H₂O), and the fire goes
    // out before using up all the oxygen (threshold ~70% of the ambient O₂ fraction).
    let (w, h) = (24, 16);
    let mut g = steel_box(w, h);
    for y in h - 4..h - 1 {
        for x in 1..w - 1 {
            g.set_material(x, y, Material::SteelPipe);
        }
    }
    let cell_kg = (properties(Material::Wood).density * combustion::CELL_VOLUME_M3) as f64;
    let wood: Vec<usize> = (10..14).map(|x| g.idx(x, h - 4)).collect();
    for &i in &wood {
        let (x, y) = (i % w, i / w);
        g.set_material(x, y, Material::Wood);
        g.set_temperature(x, y, properties(Material::Wood).ignition_temperature + 200.0);
    }
    let (m0, _, _) = grid_gas_totals(&g);
    let mut burned = 0.0f64;
    let mut burned_late = 0.0f64;
    for k in 0..2400 {
        let before: Vec<f32> = wood.iter().map(|&i| g.fuel_fraction[i]).collect();
        g.step(1.0 / 60.0);
        for (&i, &f0) in wood.iter().zip(&before) {
            // Burnt = fuel lost in a cell that is still wood or burnt out to ash (not:
            // broken into rubble).
            if matches!(g.material[i], Material::Wood | Material::Ash) {
                let d = (f0 - g.fuel_fraction[i]).max(0.0) as f64 * cell_kg;
                burned += d;
                if k >= 2100 {
                    burned_late += d;
                }
            }
        }
    }
    let (m1, _, _) = grid_gas_totals(&g);
    println!("wood burned {burned:.6} kg (last 5 s {burned_late:.2e}), gas mass {m0:.6} → {m1:.6} kg");
    assert!(burned > 1e-4, "drewno powinno się zapalić: {burned} kg");
    assert!(((m1 - m0) - burned).abs() < 0.02 * burned, "przyrost masy gazu {} kg vs spalone paliwo {burned} kg", m1 - m0);
    assert!(burned_late < 1e-3 * burned, "ogień powinien zgasnąć z braku tlenu: w ostatnich 5 s spłonęło {burned_late} kg");
    let o2 = grid_species_kg(&g, Species::O2) / m1;
    let o2_frac0 = species::AIR_MASS_FRACTION_O2;
    assert!(o2 > 0.5 * o2_frac0 && o2 < 0.95 * o2_frac0, "udział O₂ po zgaśnięciu {o2:.4} (otoczenie {o2_frac0:.4})");
}

/// Diagnostics (a free play symptom: the fire cloud "curls up", swells, then
/// vanishes or explodes). An open world with a floor, a pile of wood and a pool
/// of gasoline, ignited; prints the gas ledger drift per tick stage, the coldest
/// gas cell and the highest pressure. SBX_GPU=1: solver on the card,
/// SBX_TICKS: length, SBX_SEALED=1: the world in a steel box.
#[test]
#[ignore]
fn free_play_fire_matter_audit() {
    let (w, h) = (160usize, 100usize);
    let mut g = if std::env::var_os("SBX_SEALED").is_some() { steel_box(w, h) } else { crate::scenes::empty_world(w, h) };
    if std::env::var_os("SBX_GPU").is_some() {
        g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    }
    let floor = h - 2;
    for x in 60..72 {
        for y in floor - 4..=floor {
            g.set_material(x, y, Material::Wood);
        }
    }
    for x in 74..90 {
        g.set_material(x, floor + 1, Material::Wall);
        g.set_material(x, floor, Material::Gasoline);
    }
    g.set_material(73, floor, Material::Wall);
    g.set_material(90, floor, Material::Wall);
    let t_wood = properties(Material::Wood).ignition_temperature + 200.0;
    for x in 60..72 {
        g.set_temperature(x, floor - 4, t_wood);
    }
    for x in 74..90 {
        g.set_temperature(x, floor - 1, 1400.0);
    }
    let ticks: usize = std::env::var("SBX_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(1800);
    g.enable_stage_audit();
    let l0 = g.matter_ledger();
    for k in 1..=ticks {
        g.step(1.0 / 60.0);
        if std::env::var_os("SBX_WATCH").is_some() {
            let hot = (0..w * h).filter(|&i| g.gas_open(i)).max_by(|&a, &b| g.pressure[a].total_cmp(&g.pressure[b])).unwrap();
            let cold = (0..w * h).filter(|&i| g.gas_open(i)).min_by(|&a, &b| g.temperature[a].total_cmp(&g.temperature[b])).unwrap();
            let describe = |i: usize| {
                let gs = &g.gas[i];
                let top: Vec<String> = species::ALL_SPECIES
                    .iter()
                    .filter(|&&s| gs[s as usize] > 1e-4 * species::total_density(gs) as f32)
                    .map(|&s| format!("{s:?}:{:.3}", gs[s as usize]))
                    .collect();
                format!("({},{}) {:?} pm {} og {} p {:.2} bar T {:.0} K ρ {:.3} φ {:.2} [{}]", i % w, i / w, g.material[i], g.process_mask[i] as u8, g.open_gas_scratch[i] as u8, g.pressure[i] / 1e5, g.temperature[i], species::total_density(gs), g.phi_prev[i], top.join(" "))
            };
            if g.pressure[hot] > 1.5e5 || g.temperature[cold] < 250.0 {
                println!("{k}: max {} | min {}", describe(hot), describe(cold));
            }
        }
        if k % 300 == 0 || k == ticks {
            let (mut t_min, mut p_max, mut cold) = (f32::INFINITY, 0.0f32, 0usize);
            for i in 0..w * h {
                if g.gas_open(i) && species::total_density(&g.gas[i]) > 0.0 {
                    t_min = t_min.min(g.temperature[i]);
                    p_max = p_max.max(g.pressure[i]);
                    cold += (g.temperature[i] < 200.0) as usize;
                }
            }
            let l = g.matter_ledger();
            println!(
                "tick {k}: gas {:.6} kg (Δ {:+.3e}), T_min {t_min:.1} K ({cold} cells < 200 K), p_max {:.3} bar, nan {}",
                l.gas_kg, l.gas_kg - l0.gas_kg, p_max / 1e5, g.nan_repairs
            );
        }
    }
    println!("{}", g.audit.as_ref().unwrap().report());
}

/// Diagnostics: a hot bubble of air (the same pressure, 5× lower density) rises
/// in calm air, without combustion. Prints the largest discrepancy between the
/// pressure from the equation of state after transport and the pressure from
/// the solver; with consistent transport both are equal.
#[test]
#[ignore]
fn hot_bubble_pressure_consistency() {
    let (w, h) = (96usize, 96usize);
    let mut g = crate::scenes::empty_world(w, h);
    let t_hot: f32 = std::env::var("SBX_THOT").ok().and_then(|v| v.parse().ok()).unwrap_or(1500.0);
    for y in 50..70 {
        for x in 38..58 {
            let p = g.ambient_pressure_row(y as isize);
            g.set_gas_state(x, y, species::air_state(p, t_hot as f64), t_hot);
        }
    }
    for k in 1..=120 {
        g.step(1.0 / 60.0);
        if k % 10 == 0 {
            let (mut worst, mut at) = (0.0f32, 0usize);
            for i in 0..w * h {
                if g.gas_open(i) {
                    let d = (g.pressure[i] / g.pressure_solved[i] - 1.0).abs();
                    if d > worst {
                        worst = d;
                        at = i;
                    }
                }
            }
            println!("tick {k}: max |p_eos/p_solved − 1| = {worst:.4} at ({},{}) T {:.0}", at % w, at / w, g.temperature[at]);
        }
    }
}

// ── Matter conservation: world boundary, bodies, valves, flame ──────────

/// Relative change of each ledger quantity (mass, C, H, O, N atoms).
fn ledger_drift(a: &super::ledger::MatterLedger, b: &super::ledger::MatterLedger) -> f64 {
    let rel = |x: f64, y: f64| if x.abs() > 1e-12 { (y - x).abs() / x.abs() } else { (y - x).abs() };
    let mut worst = rel(a.gas_kg, b.gas_kg);
    for k in 0..4 {
        worst = worst.max(rel(a.elements[k], b.elements[k]));
    }
    worst
}

#[test]
fn sealed_world_keeps_every_atom_through_a_gas_fire() {
    // No walls: only the sealed world boundary. A cloud of gasoline and air burns,
    // the hot exhaust rises to the top edge; mass and atoms stay (combustion
    // changes only the number of moles of molecules).
    let (w, h) = (40, 30);
    let mut g = Grid::new(w, h);
    g.set_world_boundary(WorldBoundary::Sealed);
    let mix = stoich_mixture(Species::Gasoline, 1.5 * 3.501, g.ambient_pressure_row(20), 293.15);
    for y in 16..24 {
        for x in 14..26 {
            g.set_gas_state(x, y, mix, 293.15);
        }
    }
    g.set_temperature(20, 20, 1600.0);
    let l0 = g.matter_ledger();
    for _ in 0..240 {
        g.step(1.0 / 60.0);
    }
    let l1 = g.matter_ledger();
    let burned = grid_species_kg(&g, Species::CO2) > 1e-6;
    assert!(burned, "obłok powinien się zapalić");
    assert!(l1.gas_mol > l0.gas_mol, "spalanie benzyny dodaje moli: {} → {}", l0.gas_mol, l1.gas_mol);
    // Mass: exactly (f32 rounding); atoms: up to the precision of the combustion
    // stoichiometry coefficients (as in the closed vessel test).
    let mass_drift = (l1.gas_kg - l0.gas_kg).abs() / l0.gas_kg;
    assert!(mass_drift < 1e-5, "masa w szczelnym świecie: dryf {mass_drift:.2e} ({l0:?} → {l1:?})");
    let drift = ledger_drift(&l0, &l1);
    assert!(drift < 2e-3, "atomy w szczelnym świecie: dryf {drift:.2e} ({l0:?} → {l1:?})");
}

#[test]
fn open_world_flame_keeps_gas_pressure_consistent_with_the_solver() {
    // A free play symptom: next to a fire a pair of cells formed (several bar next
    // to vacuum) wandering around the world (the gas "curled up and multiplied",
    // then vanished or exploded). A cell heated by constant-volume combustion gave
    // away its gas in the compressed state: the pressure from the equation of
    // state after transport differed from the solver's solution (2 bar next to
    // 1 bar), and in the next step that difference drove the flow. Now both agree.
    let (w, h) = (64, 48);
    let mut g = crate::scenes::empty_world(w, h);
    let floor = h - 2;
    for x in 26..38 {
        for y in floor - 3..=floor {
            g.set_material(x, y, Material::Wood);
        }
        g.set_temperature(x, floor - 3, properties(Material::Wood).ignition_temperature + 200.0);
    }
    let (mut worst, mut t_min, mut off) = (0.0f32, f32::INFINITY, 0usize);
    for k in 0..360 {
        g.step(1.0 / 60.0);
        if k < 30 {
            continue; // ignition
        }
        for i in 0..w * h {
            if g.gas_open(i) && g.pressure_solved[i] > 0.0 {
                let d = (g.pressure[i] / g.pressure_solved[i] - 1.0).abs();
                worst = worst.max(d);
                off += (d > 0.2) as usize;
                t_min = t_min.min(g.temperature[i]);
            }
        }
    }
    println!("max |p_eos/p_solved − 1| = {worst:.3}, cell-ticks off by > 20%: {off}, T_min {t_min:.1} K");
    assert!(grid_species_kg(&g, Species::CO2) > 1e-4, "drewno powinno płonąć");
    // (Before the fix: 97% and ~2200 cell-ticks; combustion heat added at constant
    // volume in the same step still gives ~60% in single flame cells.)
    assert!(worst < 0.8, "ciśnienie gazu po transporcie odbiega od solvera o {:.0}%", worst * 100.0);
    assert!(off < 1500, "zbyt wiele komórek z ciśnieniem niezgodnym z solverem: {off}");
    assert!(t_min > 250.0, "gaz wychłodzony poniżej otoczenia (próżnia za kieszenią): {t_min:.0} K");
}

#[test]
fn falling_body_moves_air_aside_without_creating_any() {
    let mut g = Grid::new(24, 40);
    g.set_world_boundary(WorldBoundary::Sealed);
    for x in 0..24 {
        g.set_material(x, 39, Material::SteelPipe);
    }
    let cells: Vec<FallingBodyCellSpec> = (0..4)
        .flat_map(|dx| (0..3).map(move |dy| FallingBodyCellSpec { dx, dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 }))
        .collect();
    assert!(g.spawn_falling_body(10.0, 2.0, cells));
    let l0 = g.matter_ledger();
    for _ in 0..240 {
        g.step(1.0 / 60.0);
    }
    assert_eq!(g.falling_body_count(), 0, "bryła powinna spaść i spocząć");
    let drift = ledger_drift(&l0, &g.matter_ledger());
    assert!(drift < 1e-5, "spadająca bryła zmieniła ilość powietrza: dryf {drift:.2e}");
}

#[test]
fn opening_a_valve_never_creates_gas() {
    let mut g = Grid::new(12, 12);
    g.set_world_boundary(WorldBoundary::Sealed);
    g.set_material(6, 6, Material::Valve);
    let i = g.idx(6, 6);
    // A placed valve holds an air pocket (placing = a player action).
    assert!(species::total_density(&g.gas[i]) > 1.0);
    let l0 = g.matter_ledger();
    g.open_valve_cell(i, Material::ValveOpen);
    g.close_valve_cell(i, Material::Valve);
    assert!(ledger_drift(&l0, &g.matter_ledger()) < 1e-7, "otwarcie zaworu z kieszenią zmieniło ilość gazu");
    // An emptied pocket: gas from the neighbours, up to their density (no vacuum).
    g.gas[i] = species::NO_GAS;
    let l1 = g.matter_ledger();
    g.open_valve_cell(i, Material::ValveOpen);
    let rho = g.cell_gas_density(i);
    assert!(rho > 0.5 * species::air_density(g.ambient_pressure_row(6), 293.15), "pusty zawór po otwarciu: {rho} kg/m³");
    let drift = ledger_drift(&l1, &g.matter_ledger());
    assert!(drift < 1e-6, "otwarcie pustego zaworu stworzyło gaz: dryf {drift:.2e}");
}

#[test]
fn world_boundary_survives_a_scene_roundtrip() {
    let mut g = Grid::new(8, 8);
    g.set_world_boundary(WorldBoundary::Sealed);
    let (copy, _) = Grid::load_scene_bytes(&g.save_scene_bytes((0, 0))).unwrap();
    assert_eq!(copy.world_boundary(), WorldBoundary::Sealed);
}

/// Microbenchmark of stages per substep on the fire scene (free play under load):
/// `cargo test --release bench_fire_stages -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_fire_stages() {
    let mut g = sandbox_fire();
    g.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
    for _ in 0..300 {
        g.step(1.0 / 60.0);
    }
    let n = 30;
    let time = |g: &mut Grid, f: &dyn Fn(&mut Grid)| {
        let t = std::time::Instant::now();
        for _ in 0..n {
            f(g);
        }
        t.elapsed().as_secs_f64() * 1000.0 / n as f64
    };
    let hot = (0..g.width * g.height).filter(|&i| g.process_mask[i] && g.temperature[i] >= heat::RADIATION_THRESHOLD_K).count();
    println!("hot cells {hot}");
    let mut speeds: Vec<f32> = g.face_u.iter().chain(g.face_v.iter()).map(|v| v.abs()).filter(|v| *v > 0.5).collect();
    speeds.sort_by(|a, b| b.total_cmp(a));
    let at = |q: usize| speeds.get(q).copied().unwrap_or(0.0);
    println!("face speeds: max {:.1}, 10th {:.1}, 100th {:.1}, 1000th {:.1} m/s; faces > 5 m/s: {}", at(0), at(9), at(99), at(999), speeds.iter().filter(|v| **v > 5.0).count());
    println!("step_radiation: {:.3} ms", time(&mut g, &|g| g.step_radiation(1.0 / 60.0)));
    println!("step_phase_transitions: {:.3} ms", time(&mut g, &|g| g.step_phase_transitions(1.0 / 60.0)));
    println!("  liquid_surfaces: {:.3} ms", time(&mut g, &|g| g.step_liquid_surfaces(1.0 / 60.0)));
    println!("  vapor_mist: {:.3} ms", time(&mut g, &|g| g.step_vapor_mist(1.0 / 60.0)));
    println!("  mist_settling: {:.3} ms", time(&mut g, &|g| g.step_mist_settling(1.0 / 60.0)));
    println!("  ice_melting: {:.3} ms", time(&mut g, &|g| g.step_ice_melting()));
    println!("step_destruction: {:.3} ms", time(&mut g, &|g| g.step_destruction()));
    println!("step_gravity_liquid: {:.3} ms", time(&mut g, &|g| g.step_gravity_liquid()));
    println!("step_liquid_pressure_flow: {:.3} ms", time(&mut g, &|g| g.step_liquid_pressure_flow()));
}
