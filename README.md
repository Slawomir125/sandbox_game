# sandbox_game

A 2D physics sandbox where you build working machines out of matter: gas, fire,
fuel, liquids, solid bodies, joints and simple control logic. Then you watch
real physics decide whether they run.

The demo scenes include an Otto engine, a Diesel engine, a boxer engine and a Wankel engine.
None of them is scripted. Each one is built only from the blocks the player can
use. Pistons move because burning fuel raises gas pressure in a cylinder, valves
open because a rule reads the crank angle, and the engine stalls if the timing,
fuel or exhaust is wrong.

## Why

This project is an experiment in **vibe coding**.

The goal: **build a realistic physics simulator without writing a single line
of code by hand.** All of the code in this repository was written by an AI coding agent
([Claude Code](https://claude.com/claude-code)). The human side of the project
did what a lead does: chose the direction, described the behaviour wanted,
played the game, reported what looked wrong, and decided what to keep and what
to throw away.

The questions behind the experiment:

- How far can you get on a domain that is hard to fake (fluid dynamics,
  combustion, rigid bodies) by directing instead of typing?
- Does the result stay physically honest, or does it drift into tricks that only
  look right?
- What does the human still have to bring: taste, testing, persistence,
  knowing when a "fix" is a hack?

## Core principles

- **Realistic, not scripted.** Behaviour comes out of the simulation
  (pressure, temperature, chemistry, momentum), never from animations or special
  cases for a given scene.
- **General tools.** The reference engines are only demos. Physics and tools
  stay general, so anything the player builds follows the same rules.
- **Conservation matters.** Mass and energy must not appear or vanish. When
  they do, it is a bug to find, not a number to tune.
- **Zero handwritten code.** Every change, including fixes, tests, shaders and
  this README, goes through the agent.

## What is simulated

- Compressible gas flow on a grid, with a pressure solve on the GPU (wgpu
  compute shaders, multigrid / conjugate gradient)
- Heat transfer and combustion of fuels, with burnt products and exhaust
- Liquids (work in progress)
- Rigid bodies: falling, rotating and sliding parts, joints, friction
- Valves, check valves, injectors, sensors, and an "ECU" made of simple text rules
  that drive actuators from sensor readings

## Status

An experiment, not a finished game. Expect rough edges. Complex scenes run
slower than real time, and performance work is ongoing.

## Download

Prebuilt Linux and Windows builds are attached to
[Releases](../../releases). Unpack the archive and run `sandbox_game`
(`sandbox_game.exe` on Windows).

You need a GPU with Vulkan (Linux) or DirectX 12 / Vulkan (Windows) support and
up-to-date drivers.

Saved scenes go to `~/.local/share/sandbox_game/scenes` (Linux) or
`%APPDATA%\sandbox_game\scenes` (Windows). If a `scenes` folder exists in the
directory you start the game from, it is used instead (portable mode).

## Build from source

```sh
cargo run --release
```

Requires a recent stable Rust toolchain.

## License

[MIT](LICENSE)
