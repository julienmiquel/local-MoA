Build a complete, 60 FPS **Retro Arcade & 8-Bit Tetris Game** playable in the browser inside `<TARGET_FOLDER>/05-retro-tetris` in one shot.

### 1. Visual Aesthetic & Switchable Retro Hardware Themes
- Render everything at 60 FPS on an HTML5 `<canvas>` with crisp pixel art, beveled 8-bit block shading, and toggleable CRT scanlines / curvature (`C` key or HUD toggle).
- Include **3 Live-Switchable Retro Visual Themes** (`T` key or UI selector):
  1. **1989 Arcade CRT Neon (Default)**: Deep phosphor black `#07080D` backdrop, glowing cyan/magenta arcade cabinet bezel, high-contrast beveled tetrominoes with specular pixel highlights.
  2. **1989 DMG-01 Handheld Dot-Matrix**: Authentic 4-shade olive LCD palette (`#0F380F`, `#306230`, `#8BAC0F`, `#9BBC0F`) with subtle pixel grid matrix.
  3. **1989 8-Bit NES TV**: Classic NTSC console palette with level-dependent color cycling every 10 levels.
- **Strict Asset Rule**: Do NOT reference external image or audio files that could 404. All pixel fonts, block textures, cabinet frames, particles, and 8-bit chiptune music must be procedurally generated in code.

### 2. Authentic Tetris Mechanics (Guideline + Classic Precision)
- **Playfield**: Standard **10 columns × 20 visible rows** (plus 2 hidden buffer rows at the top for spawning).
- **7 Canonical Tetrominoes**:
  - `I` (Cyan, 4×1 bar), `O` (Yellow, 2×2 square), `T` (Purple, T-block), `S` (Green, right skew), `Z` (Red, left skew), `J` (Blue, left hook), `L` (Orange, right hook).
- **7-Bag Randomizer**: Generate pieces in shuffled bags of all 7 tetrominoes so players never suffer unfair piece droughts.
- **Super Rotation System (SRS) & Wall Kicks**:
  - Support both Clockwise (`Up` / `X` / `W`) and Counter-Clockwise (`Z` / `Ctrl`) rotation with full SRS wall-kick and floor-kick offset tables so pieces can twist into tight overhangs and T-Spin slots.
- **Hold Queue & Next Queue**:
  - **Hold Box** (`Shift` or `C` key): Swap the active piece with the held piece once per lock cycle.
  - **3-Piece Next Preview**: Display the next 3 upcoming tetrominoes on the right panel.
- **Ghost Piece**: Render a translucent/outlined landing preview at the exact drop destination (toggleable via `G`).
- **Lock Delay & Responsive Input (DAS / ARR)**:
  - Implement a **500ms Lock Delay** on surface contact (resets up to 15 times on horizontal movement/rotation) so high-speed levels remain playable.
  - Implement snappy Delayed Auto Shift (`DAS = 130ms`) and Auto Repeat Rate (`ARR = 30ms`) for `Left`/`Right` (`A`/`D`), Soft Drop (`Down`/`S`), and instant **Hard Drop** (`Space`) with a vertical motion trail and subtle screen thud.

### 3. Scoring, Game Modes & Progression
- **3 Playable Modes** selectable from the Title Screen:
  1. **Marathon (Classic)**: Endless survival with gravity speed increasing every 10 cleared lines (Levels 1 to 20+).
  2. **40-Line Sprint (Time Attack)**: Clear 40 lines as fast as possible with a millisecond stopwatch.
  3. **2-Minute Ultra**: Score as many points as possible before the 120-second countdown expires.
- **Official Scoring Formula**:
  - Single = `100 × Level`, Double = `300 × Level`, Triple = `500 × Level`, **TETRIS (4-Line Clear)** = `800 × Level`.
  - **T-Spin Detection**: Award `400 × Level` (T-Spin), `800 × Level` (T-Spin Single), `1200 × Level` (T-Spin Double), `1600 × Level` (T-Spin Triple).
  - **Back-to-Back (`1.5×`)** bonus for consecutive Tetrises or T-Spins, plus a **Combo Counter** (`50 × combo × Level`), Soft Drop (`1 pt/cell`), and Hard Drop (`2 pts/cell`).
- **Line Clear Juice**:
  - Flash cleared rows with a classic 180ms horizontal white-out wipe + burst of pixel debris particles + floating callout banners (`DOUBLE!`, `TRIPLE!`, `TETRIS!`, `T-SPIN!`, `BACK-TO-BACK x1.5!`).

### 4. Procedural 8-Bit Chiptune Music & SFX Engine (Web Audio API)
- Build a multi-channel **8-Bit Chiptune Synthesizer** using `AudioContext` (Square wave lead with duty-cycle modulation, Triangle wave bassline, and LFSR Noise percussion):
  - **Music Type-A**: Iconic upbeat Russian folk-inspired Korobeiniki 8-bit chiptune loop that dynamically accelerates by `1.35×` tempo when the stack reaches the top 5 danger rows!
  - **Music Type-B**: Upbeat arcade synth arpeggio loop, plus `M` to mute or switch tracks.
  - **Retro SFX**: Distinct 8-bit sound effects for lateral tick, rotation chirp, hold swap, soft drop step, hard drop bass thud, 1–3 line clear arpeggio, 4-line **TETRIS** fanfare, Level-Up jingle, and top-out curtain close.

### 5. State Machine, Arcade Leaderboard & Verification
- Implement full game states: `TITLE_ATTRACT` -> `MODE_SELECT` -> `PLAYING` -> `PAUSED` (`P`/`Esc`) -> `GAME_OVER` with a classic **3-Initial Arcade High Score Entry (`AAA`)** persisted in `localStorage`.
- Serve the game locally, open it in a browser, verify 0 console errors, and confirm piece spawning, rotation wall kicks, hold queue, hard drop, line clearing, and Web Audio synthesis work flawlessly.
