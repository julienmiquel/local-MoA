Build a complete, 60 FPS pixel-faithful **Super Mario Bros. (1985 NES) — World 1-1** playable in the browser inside `<TARGET_FOLDER>/07-retro-mario-1` in one shot.

### 1. Authentic NES Resolution, Pixel Rendering & Zero External Assets
- Render on an HTML5 `<canvas>` at native NES aspect ratio (`256×240` logical pixels scaled up with crisp integer pixel scaling `image-rendering: pixelated`).
- **Strict Asset Rule**: Do NOT reference external `.png` sprite sheets or `.mp3` files that could 404. Render all 8-bit sprites (Small Mario, Super Mario, Fire Mario, Goombas, Koopa Troopas, Super Mushrooms, Fire Flowers, Starman, Coins, Bricks, animated `?` Blocks, Warp Pipes, Flagpole, Castle, Clouds, Bushes) using embedded pixel-art matrices drawn onto offscreen sprite canvases using the authentic NES hardware hex palette (Sky Blue `#5C94FC`, Brick Red `#C84C0C`, Pipe Green `#00A800`, Gold `#FC9838`).

### 2. Complete, Tile-Faithful World 1-1 Level Layout (`212 × 15` Tiles)
Recreate the full horizontal scrolling World 1-1 stage from start (`X = 0`) to the Castle (`X = 204`) with camera scrolling that follows Mario forward:
1. **Opening Section (`Tiles 0–28`)**:
   - First `?` Block at `X=16, Y=9` (yields a spinning Coin).
   - Classic 5-block row at `X=20..24, Y=9` (`Brick`, `? [Mushroom/Fire Flower]`, `Brick`, `? [Coin]`, `Brick`) with a high `?` Block at `X=22, Y=5`.
   - First **Goomba** patrolling at `X=22`.
2. **The 4 Green Warp Pipes (`Tiles 28–60`)**:
   - Pipes at `X=28` (height 2), `X=38` (height 3), `X=46` (height 4), and `X=57` (height 4) with patrolling Goombas between them.
   - **Playable Underground Bonus Coin Room**: Pressing `Down` / `S` while standing on top of the 3rd pipe (`X=46`) plays the classic pipe-descent animation and warps Mario into the subterranean blue-brick **Bonus Coin Room** (3 rows of collectible coins + exit pipe on the right that warps Mario back up to the main stage at `X=163`!).
3. **First Pit & Hidden 1-Up Block (`Tiles 63–75`)**:
   - Hidden invisible block at `X=64, Y=8` just before the first 2-tile bottomless pit (`X=69..70`) containing a green **1-Up Mushroom**!
4. **Mid-Level Elevated Walkways, Multi-Coin Brick & Starman (`Tiles 77–130`)**:
   - Elevated brick platform (`Y=5`), Multi-Coin Brick at `X=94, Y=9` (can be hit up to 10 times before turning into a solid Empty Block), and the **Starman (Super Star)** block at `X=101, Y=9` that bounces out and grants 12 seconds of rainbow-flashing invincibility.
   - **Koopa Troopa** at `X=107` and Goomba pairs.
5. **Block Staircases, Final 8-Step Pyramid, Flagpole & Castle (`Tiles 134–210`)**:
   - Symmetric 4-step stone staircases (`X=134..143` and `X=148..158` with the 2-tile gap between them).
   - Final 8-step tall staircase (`X=181..189`) leading to the **End-of-Level Flagpole (`X=198`)** and **Brick Castle (`X=202`)**.

### 3. Authentic NES Mario Physics, Power-Ups & Enemy Interactions
- **Controls & Feel**:
  - `Left`/`Right` (`A`/`D`) to walk, hold `Shift`/`X` to **B-Button Sprint**, `Space`/`Z`/`W`/`Up` to **Jump** (variable jump height: holding jump keeps low gravity during ascent; releasing early cuts the jump short), `Down`/`S` to crouch (as Super/Fire Mario) or enter Warp Pipes.
  - Authentic horizontal inertia, acceleration, and **skidding turnaround sprite + sound** when reversing direction at high speed.
- **3 Mario Power-Up States**:
  1. **Small Mario** (16×16 px): Bumps Brick blocks upward (killing enemies standing on top of them) without breaking them.
  2. **Super Mario** (16×32 px): Grows with the classic 3-step pause-transform animation upon collecting a **Super Mushroom**. Headbutting a Brick block from below **shatters it into 4 spinning brick fragments** (`+50 pts`). Taking enemy damage shrinks Mario back to Small with 2 seconds of blinking invulnerability frames.
  3. **Fire Mario** (16×32 px white/red palette): Unlocked when hitting a power-up block while already Super. Pressing `Shift`/`X` throws bouncing **Fireballs** that bounce across the ground and defeat Goombas and Koopas on impact (`+200 pts`).
- **Enemy Mechanics & Combo Scoring**:
  - **Goomba**: Walks laterally, reverses on pipes/edges; flattens when stomped (`+100 pts`) or flips upside-down when hit by a fireball, shell, Starman, or bumped block below.
  - **Koopa Troopa**: Retreats into a stationary **Green Shell** when stomped; touching or stomping the shell kicks it at high speed across the ground, knocking out every enemy in its path with escalating combo pop-ups (`100 -> 200 -> 400 -> 800 -> 1000 -> 2000 -> 4000 -> 8000 -> 1UP`).
- **Flagpole Slide & Fireworks**:
  - Grabbing the Flagpole awards `100`, `400`, `800`, `2000`, or `5000` points depending on height, slides Mario down as the green flag drops, marches Mario into the Castle door, converts remaining `TIME` ticks into `50 pts` each with rapid tally beeps, and launches **1, 3, or 6 Fireworks** above the castle if the timer stopped on a `1`, `3`, or `6`!

### 4. NES 2A03 Web Audio API Chiptune & SFX Synthesizer
- Build a pure **Web Audio API (`AudioContext`) NES 2A03 Sound Engine** (Pulse 1, Pulse 2, Triangle Bass, and Noise channels—zero external audio files):
  - **Music Tracks**: Full note-accurate **Overworld Theme** (`Ground BGM`), **Underground Coin Room BGM**, **Starman Invincibility BGM**, **Hurry Up** (`TIME < 100`), **Course Clear Fanfare**, **Player Down**, and **Game Over** jingle.
  - **Authentic 8-Bit SFX**: Small Jump, Super Jump, Coin Ding (`B5 -> E6`), Block Bump, Brick Smash (noise burst), Power-Up Sprout arpeggio, Power-Up Eattransform, Pipe Warp/Power-Down, Fireball throw, Kick/Stomp, 1-Up chime, Flagpole slide, and Timer tally ticks.

### 5. Classic NES HUD & Self-Verification
- Display the authentic top HUD (`MARIO` 6-digit score, flashing Coin icon `×00`, `WORLD 1-1`, `TIME` counting down from `400`, and Lives indicator) plus a `TITLE_SCREEN`, `PAUSED` (`P`/`Esc`), and `STAGE_CLEAR` / `GAME_OVER` flow with instant replay (`R` / `Enter`).
- Serve the game locally, open it in a browser, verify 0 console errors, and test jumping, hitting `?` blocks, collecting the Super Mushroom, stomping Goombas, entering the Underground Pipe, and reaching the Flagpole.
