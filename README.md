<p align="center">
  <img src="erebus-logo.png" alt="Erebus" width="400">
</p>


# Erebus

A UCI engine that has been a passion project for many years. After many failed attempts in C and C++ (fighting the language), I decided to learn Rust and start from scratch with what I've learned and have a clean slate.  This is the result.  Version 2.1.x  was my initial release and had a barely modified network based on the bullet simple example. Fast to train and learn about NNUE.  Version 2.2.x  is my midlevel attempt, still somewhat simple but much stronger than the mini net.  Version 3.0.x  moves to a large net that adds attack (threat) and pawn-pair features. It is currently rated \#125 on CCRL. 

Enjoy!

Disclosure: AI-assistance.  Initially utilized AI to help with inference code. It also found a bug in my syzygy probing that resulted in the game tree ignoring probe results and instead passed the first legal root move.  Explains some of the funny end games v2.1.1 users might have seen. It also found a 2 line bug that was causing memory alignment issues.

---

## Building

```bash
cargo build --release
./target/release/erebus
```

Requires Rust 1.88 or newer (edition 2024). The default build is portable and
detects AVX2 at runtime. To tune the binary for the machine that builds it
(it may then not run on an older CPU), set the target yourself:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The network (`nets/net.nnue`) is embedded into the executable, so the binary
is self-contained. It is too big for git, so the first build downloads it
(182 MB, needs `curl`) from [erebus-networks](https://github.com/jshriver/erebus-networks)
and checks it against `nets/net.sha256`.

Embedding makes a build slow. While developing, `cargo build --release
--no-default-features` reads the net from the source tree at startup instead.

---

## Evaluation

NNUE only; there is no handcrafted evaluation.

- **Architecture:** `(HalfKAv2_hm + threats/pawn-pairs -> 1024, pairwise -> 512) x 2
  -> 32 -> 32 -> 1`. Per perspective:
  - *HalfKAv2_hm*: 768 color x piece x square inputs for each of 32 king
    buckets (one per square of files a-d; a king on e-h mirrors the board
    horizontally), 24 576 inputs.
  - *Threats + pawn pairs*: (attacker, attacked piece) pairs among non-king
    pieces (2 x 29 904 inputs), plus every pair of pawns within one file of
    each other (4 560 inputs), 64 368 inputs. Pawn threats count only against
    knights and rooks, bishop and rook threats skip queens, and two pieces of
    the same type attacking each other count once.
  - The 1024-wide feature transformer is clamped to [0, 1] and its two halves
    multiplied pairwise, giving 512 per side. Both sides then feed a 1024 -> 32
    layer, a 64 -> 32 layer, and a 128 -> 1 output. Each hidden layer outputs
    [SCReLU, CReLU] of its values, and the output reads both hidden layers
    (skip connection). 8 output buckets, chosen by piece count, select the
    dense weights.
- **Quantisation:** QA = 255 (i16) on the feature transformer, QB = 64 (i8) on
  the dense layers, f32 biases, eval scale 400. Trained with
  [bullet](https://github.com/jw1912/bullet) by
  [erebus-trainer-large](https://github.com/jshriver/erebus-trainer-large).
- **Incremental accumulators:** each perspective keeps two i16 accumulators on
  a per-ply stack, computed lazily when an eval is requested. The HalfKA one
  toggles at most 4 features per move; a king move rebuilds it from a
  per-king-square cache. The threat one is updated from the squares a move
  changed and the sliders that see them, and is rebuilt only when that side's
  king crosses between the d- and e-files.
- **Eval cache:** recent evals are kept by Zobrist hash, so a position reached
  again skips the forward pass.
- **SIMD:** AVX2 on x86-64 and NEON on aarch64, with a scalar fallback.
  The 1024 -> 32 layer skips input pairs that are zero after the pairwise
  product. Tests check the SIMD kernels against the scalar reference, and the
  forward pass against a float reference read straight from the net file.

---

## Search

| Area | Features |
|---|---|
| **Framework** | Iterative deepening, principal variation search, aspiration windows, triangular PV table |
| **Transposition table** | Lock-free (XOR-verified) shared table, depth-preferred replacement with per-search generation aging, mate scores stored ply-adjusted |
| **Pruning** | Reverse futility, razoring, adaptive null-move, futility, late-move, history, SEE, and mate-distance pruning |
| **Reductions / extensions** | Log-log late-move reductions, internal iterative reductions, check extension, singular extensions (with double and negative extensions and a multi-cut style cutoff) |
| **Move ordering** | TT move, promotions, MVV-LVA captures, two killers per ply, counter-move, threat-aware history (`[stm][from][to][from attacked][to attacked]`) with gravity and malus |
| **Eval correction** | Static eval adjusted by a pawn-structure correction history |
| **Draws** | Repetition (first recurrence inside the tree), 50-move rule, insufficient material |
| **Quiescence** | Captures and promotions, SEE filter, TT probe, full evasions when in check |
| **Parallelism** | Lazy SMP: helper threads with staggered start depths share the TT |
| **Endgames** | Syzygy WDL/DTZ probing via `shakmaty-syzygy` |

History, counter-move and pawn correction tables carry over from one move of a
game to the next (history is decayed at the start of each search).
`ucinewgame` clears them.

---

## UCI

### Options

| Option | Type | Default | Notes |
|---|---|---|---|
| `Hash` | spin | 16 | TT size in MB (1–1024), rounded down to a power of two (100 gives 64) |
| `Threads` | spin | 1 | Search threads (1–512) |
| `Ponder` | check | false | See [Pondering](#pondering) |
| `MultiPV` | spin | 1 | Number of best lines to search and report (1–256), each as `info ... multipv N ...`. Analysis aid: extra lines cost search time. At 1 the output has no `multipv` field |
| `Move Overhead` | spin | 30 | ms reserved per move for GUI / network lag (0–5000); raise it if the engine still loses on time. `MoveOverhead` is accepted too |
| `SyzygyPath` | string | `<empty>` | One or more directories, `;`-separated. Reports `info string Syzygy: found N WDL and N DTZ files, up to K-piece tablebases` |
| `SyzygyProbeDepth` | spin | 1 | Minimum remaining depth for in-search probes (1–100); positions with fewer pieces than the smaller of `SyzygyProbeLimit` and the largest loaded tablebase are probed at any depth |
| `Syzygy50MoveRule` | check | `true` | Treat wins and losses that the 50-move rule turns into draws as draws |
| `SyzygyProbeLimit` | spin | 7 | Maximum number of pieces to probe (0–7); 0 disables tablebase use |
| `EvalFile` | string | `<embedded>` | Diagnostic: load a different net of the same architecture from disk |
| `UCI_Chess960` | check | `false` | Castling in king-takes-rook notation (`e1h1`) for Chess960 GUIs. Castling from any start square works regardless; FENs may use `KQkq` / X-FEN or Shredder-FEN (`HAha`) castling fields |
| `SeePruneDepth` | spin | 3 | Tuning: max depth for SEE pruning (0 disables it) |
| `SeeNoisyMargin` | spin | 120 | Tuning: SEE pruning margin for captures/promotions, cp per ply (depth ≤ 3) |
| `SeeQuietMargin` | spin | 60 | Tuning: SEE pruning margin for quiet moves, cp per ply; 1000 disables it |

### Commands

All standard commands are supported: `uci`, `isready`, `ucinewgame`,
`position startpos|fen ... [moves ...]`, `go`, `stop`, `ponderhit`,
`setoption`, `quit`.

`go` accepts `wtime` / `btime` / `winc` / `binc` / `movestogo`, `movetime`,
`depth`, `nodes`, `infinite` and `ponder`.

Debug commands (non-standard):

| Command | Output |
|---|---|
| `d` | Print the board |
| `fen` | Print the current FEN |
| `eval` | Static NNUE evaluation, side-to-move relative |
| `perft N` | Perft divide to depth N |
| `genfens N seed S book <path\|None>` | Print N random opening FENs as `info string genfens <fen>`, from the start position or from an EPD/FEN book; positions scoring beyond ±1000 are rejected |

Commands can also be passed as arguments, one per argument. The engine runs
them in order and exits:

```bash
erebus "position startpos" d eval
```

### Info output

Each completed iteration prints `depth`, `score` (`cp` or `mate`), `nodes`,
`nps`, `hashfull`, `tbhits`, `time` and `pv`. Nodes, nps and tbhits are totals
across all search threads.

### Pondering

`bestmove` includes `ponder <move>` when the PV predicts a reply.

- **Standard `go ponder`:** the engine searches until `ponderhit` (switching
  to the normal time limits from that moment) or `stop` (the ponder missed).
  `bestmove` is printed in both cases, as UCI requires.
- **Autonomous pondering:** some controllers never send `go ponder`, for
  example ICS bridges that only relay `position` / `go`. For those, when
  `Ponder` is enabled the engine keeps searching the predicted position on all
  threads after it moves. The next command (other than `isready`) stops it,
  and the warmed TT carries into the real search.

`setoption name Ponder value false` turns off both kinds of pondering.

### Time management

| Parameter | Value |
|---|---|
| Allocation | `(time_left + (increment − overhead) × (movestogo − 1)) / movestogo` (movestogo default 40), capped at `time_left / 5` |
| Soft limit | `0.6 × allocation`, scaled 0.8–1.2× by how far the search score is from the static eval; checked between iterations from depth 4 |
| Hard limit | `2.5 × allocation`, capped at `time_left / 3`; aborts mid-iteration |
| Overhead | `Move Overhead` (default 30 ms) is taken off `time_left` for this move and off the increment for every move after it |

`time_left` here is the clock after the overhead is taken off. When
`movestogo` is below 5, both caps are `time_left / 2` instead. The clock
runs from when `position` (or `go`, if something came in between) arrives,
so the engine's own setup time counts against the move.

`movetime`, less the overhead, sets both limits. `infinite` and `nodes`
searches ignore `wtime` / `btime`. A `depth` search has no clock unless
`wtime` / `btime` or `movetime` is given too.

---

## Command-line flags

| Flag | Effect |
|---|---|
| `--threads N` | Starting `Threads` value |
| `--hash MB` | Starting `Hash` value |
| `--syzygy-path PATH` | Load tablebases at startup (same as `SyzygyPath`) |
| `--eval-file PATH` | Load a net from disk instead of the embedded one (diagnostic) |
| `--probe-fen "FEN"` | Print the NNUE eval of one position and exit |
| `--probe FILE [--probe-threads N]` | Batch-evaluate a FEN-per-line file and report throughput |
| `--probe-symmetry "FEN" "MIRROR"` | Evaluate a position and its color-flipped mirror |

Flags also accept the `--flag=value` form.

`erebus bench [depth]` searches a fixed set of positions (default depth 14) and
prints the total nodes and nps.

### Training data generation

```
erebus --datagen out.binpack --games 100000 --threads 4 --nodes 5000
```

Plays self-play games from the start position and writes them as Stockfish
binpacks (one `out.t<N>.binpack` per thread, never overwriting an existing
file). Each game is one binpack chain: a few random plies, then searched
moves. Every position is searched, so the random plies get real scores; the stored move is the one played.

| Flag | Default | Effect |
|---|---|---|
| `--games N` | 10000 | Games to play |
| `--nodes N` | 5000 | Soft node budget per move, jittered to N–1.5N |
| `--random-plies N` | 4 | Random legal moves from the start position |
| `--seed N` | clock | RNG seed (thread N uses a derived seed) |
| `--hash MB` | 16 | Transposition table per thread |
| `--syzygy-path PATH` | | End games on a tablebase result |
| `--eval-file PATH` | | Generate with a different net |

Repeated openings are rejected, as are openings scoring beyond ±1000.
Adjudication: win at |score| ≥ 2500 for 4 plies; draw from ply 80 at
|score| ≤ 10 for 8 plies; plus mate, stalemate, repetition, 50-move rule,
insufficient material and tablebases. Games reaching 600 plies are scored as
draws. Scores are clamped to ±32000, so mate
and TB scores fall outside the trainer's |score| ≤ 10000 filter.

---

## Source layout

| File | Purpose |
|---|---|
| `main.rs` | Entry point, CLI flags |
| `uci.rs` | UCI loop, time allocation, Lazy SMP and ponder thread management |
| `search.rs` | Iterative deepening, PVS, quiescence, move ordering, pruning |
| `nnue.rs` | Net loading, accumulators, SIMD forward pass |
| `eval.rs` | Evaluation entry point and score constants |
| `board.rs` | Position state, FEN, make/unmake with incremental NNUE updates |
| `movegen.rs` | Legal move generation (pin/check-aware) and perft |
| `moves.rs` | Move encoding, flags, `MoveList` |
| `bitboard.rs` | Masks, magic bitboards, between/line tables |
| `see.rs` | Static exchange evaluation |
| `tt.rs` | Transposition table |
| `syzygy.rs` | Tablebase probing via `shakmaty-syzygy` |
| `datagen.rs` | Self-play training data generation (binpacks via `sfbinpack`) |
| `bench.rs` | Fixed-position benchmark (`bench`) |
| `genfens.rs` | Random opening generation (`genfens`) |
| `probe.rs` | Standalone NNUE probe modes |
| `zobrist.rs` | Compile-time Zobrist keys |
| `rng.rs` | Small xorshift PRNG (datagen, genfens) |

---

# Appreciation

* All the users of <talkchess.com>, the knowledge and camaraderie over the years.
* CCRL and its testers and their dedication to computer chess.
* <https://chessprogramming.org/> for its wealth of knowledge and ideas
* Niklas Fiekas for the wonderful rust shakmaty and shakmaty-syzygy crates for syzygy probing.
* Ronald de Man for creating the syzygy egtbs.
* Steinar H. Gunderson for hosting the massive syzygy dataset on <http://tablebase.sesse.net/>
* Graham Banks and the entire CCRL team for their years of hardwork and dedication.
* Dr. Bob Hyatt who inspired me to get into this hobby in the late 90s.  Been hooked since.

## License

GPL-3.0; see [LICENSE](LICENSE).
