# World Engine: the claims, registered before each sealed run

This file is committed, with the seal (`SEAL.json`), before a run is made. The verdicts are worked out by `src/claims.mjs`
from the recorded run (`data/run.json`, and `data/speed.json` for W3), and the bars in that file are the bars below. A claim
that fails stays on the page, failed, in red. No bar is moved after a run, and no bar moved between rounds.

# Round 2 (registered before the round-2 run)

## What round 1 left red, and its measured cause

**W3 red, 2.5×.** In the browser that timed it, every CEM round brought its scores back from the GPU to the processor before
the next round could start: three round-trips per plan, and an empty round-trip there took 32–51 ms. The latent planner's time
was almost all waiting.

**W4 red, R@1 0.3% in one seed.** Round 1's diagnosis: the rotation carried the agent's cell but not the box layout. Round 2's
development (warehouse map only) measured further, with a linear read-out of each encoder's features: the TEXT world model
carried neither the agent's cell nor the box layout (R² ≈ 0 in every variant tried). Its encoder was one flat network over
48 fixed token slots, and the captions shuffle their clauses, swap synonyms and say "row r column c" either way round, in
digits or words: such a network cannot tie "column three" to "the robot" when the phrase moves. The image model carried the
agent (R² 0.3–0.7 as a one-hot cell) but not the box layout either.

## What round 2 changes (the substrate, not the combine)

1. **Topology, the planner: the whole CEM on the GPU** (`page/cem-gpu.js`). Every round — draw the action sequences, imagine
   each one forward through the world model, score, rank, keep the elites, refit — runs on the GPU in ONE submission, and the
   plan comes back in ONE readback. Both planners use it, so the race stays like for like. The dice are a counter hash
   (`hashU` in `src/planner.mjs`: the same draw for the same plan key, round, sequence and step on either side) and the refit
   is worked in f32 on both sides, so the page checks the GPU planner round by round against the gated CPU kernel (same dice,
   same scores, same refit, same kept plan) before it trusts it, and falls back to the CPU kernel if it ever disagrees.
2. **Topology, the text encoder: the clause reader** (`clausify`, `makeClauseEncoder` in `src/predictor.mjs`). A caption is cut
   into clauses at "and"; ONE small network shared by every clause (what the cell layer is to the image) turns each clause
   into a code of what is where; the codes are summed, so clause order cannot matter and the number of boxes still shows.
   No image ever reaches the text model and no text the image model: the two are still trained apart, and W4 still asks
   whether one rotation joins them.

**Tried in development and dropped (not in the sealed design):** batches that mix room-grouped stretches with fresh-room
stretches (on three development seeds they weakened the text model, R@1 2.0% and 1.7% against 5.3% and 4.0% without, and made
neither encoder carry the boxes); batches grouped by AGENT (same agent, rooms that differ): the image encoder then carried the
boxes (R² 0.16–0.23) but lost the agent, and planning collapsed to 3 and 0 goals of 16. Neither encoder carries the box
layout in the sealed design; that is the named open cause for the next round.

## The runs

**The primary (the verdict): fresh.** The garden map, never sealed on and never tuned on (development used warehouse; garden
was only used to train the page's ready-made model in round 1); model seeds 6101, 6202, 6303 and data salts 23/29/31/37, never
used. Configuration frozen in `data/sealed-config.json`; record `data/run.json`.

**The frozen comparable (secondary, reported, not the verdict):** round 1's map (rooms), seeds and salts, run with round 2's
design, so the change shows against round 1 like for like. `data/sealed-config-frozen.json`; record `data/run-frozen.json`.

Everything else is round 1's design unchanged: the cell encoder, the residual predictor, LeJEPA + SIGReg (λ = 0.02), two steps
unrolled, slowness β = 0.3, batches grouped 16 stretches to a room, 3000 steps; CEM with 256 sequences, 8 steps, 3 rounds,
24 elites; a 24-step budget; 40 episodes per seed, goals 3 to 9 moves away; 300 held-out transitions; W4 on 300 validation and
300 test states, whitened backbone features, k = 16.

## The claims (the same four, the same bars)

**W1 · The latent predictor learns what actions do.** Held-out error below a RANDOM predictor of the same form AND below
"nothing changes", in every seed.

**W2 · Latent MPC reaches goals pixel MPC cannot.** More goals reached than pixel MPC on the same 40 episodes, step budget and
planner budget, in every seed.

**W3 · Latent MPC plans at least 10× faster.** Median time per plan, pixel ÷ latent, at least 10, on one backend with the same
planner budget. **Protocol, named before the timing:** the live page, its own "Time both planners here" control (one warm-up
plan, then the median of 9), the garden model, run in BOTH Chromium browsers on the builder's laptop (Google Chrome and
Microsoft Edge, Intel Iris Xe graphics), each in a fresh profile driven over the DevTools protocol, the tab in front, no local
model running. **Every browser named must clear 10×.** The receipt records each browser's own empty GPU round-trip and the
readbacks per plan (1). Reported, no bar: where a browser's own round-trip F is large, a plan pays it once, so the ratio there
is (P + F) ÷ (L + F); the page's control measures F on the visitor's machine.

**W4 · One rotation still joins image and text.** After both world models trained on transitions: one orthogonal rotation
fitted on 300 validation states gives text → image exact-state retrieval on 300 test states at least 5× chance AND a lower
Procrustes residual than the same two encoders untrained, in every seed.

## Reported, no bar

The predictor's error with the actions shuffled; the text model's own W1 numbers; the pixel model's frame error; a random walk
on the same episodes; time per plan on the CPU in Node; R@5 and mutual 10-NN; and what each encoder carries (the agent's cell,
the box layout), read out linearly on the W4 states.

# Round 1 (sealed e316f515dfae, kept as it was run)

This file is committed, with the seal (`SEAL.json`), before the run is made. The verdicts are worked out by
`src/claims.mjs` from the recorded run (`data/run.json`, and `data/speed.json` for W3), and the bars in that file are
the bars below. A claim that fails stays on the page, failed, in red. No bar is moved after the run.

### The design (frozen in `data/round-1/sealed-config.json`)

An image world model — a cell encoder and an action-conditioned predictor P(z_t, a_t) → ẑ_{t+1} — trained from scratch
with LeJEPA + SIGReg (λ = 0.02) on two-view transitions, the prediction held to the next state's views by the invariance
term, two steps unrolled, a slowness term (β = 0.3), batches grouped 16 stretches to a room. A text world model of the same
form on the same transitions, trained separately. A pixel world model (next frame by MSE, same residual-MLP form, same
steps) as the baseline. Latent MPC and pixel MPC: the same Cross-Entropy Method (256 sequences, 8 steps, 3 rounds, 24
elites), the same 24-step budget, the same 40 episodes per seed (goals 3 to 9 moves away, around walls and boxes).

**Fresh and sealed.** The map is "rooms", which the build was never tuned on (all development used "warehouse"); the model
seeds 5101, 5202, 5303 and every data salt were never used while building.

### The claims

**W1 · The latent predictor learns what actions do.** On 300 held-out transitions, the trained predictor's error (mean
squared, per latent dimension, against the mean of two fresh views of the next state) is below a RANDOM predictor of the
same form AND below "nothing changes" (ẑ_{t+1} = z_t), in every seed.

**W2 · Latent MPC reaches goals pixel MPC cannot.** On the same 40 episodes, with the same step budget and planner budget,
latent MPC reaches more goals than pixel MPC, in every seed.

**W3 · Latent MPC plans at least 10× faster.** In a browser, on one backend, with the same planner budget: the median time
per plan of pixel MPC divided by that of latent MPC is at least 10. Recorded in `data/speed.json` by the page's own
"Time both planners here" control; the page lets every visitor re-measure it on their machine.

**W4 · One rotation still joins image and text.** After both world models trained on transitions: one orthogonal rotation
fitted on 300 validation states (whitened backbone features, k = 16) gives text → image exact-state retrieval on 300 test
states at least 5× chance, AND a lower Procrustes residual than the same two encoders untrained, in every seed.

### Reported, no bar

The predictor's error with the actions shuffled; the text world model's own W1 numbers; the pixel model's frame error
against "nothing changes"; a random walk on the same episodes; time per plan on the CPU in Node; R@5 and mutual 10-NN.

### What is not claimed

One sealed map and three seeds; other worlds get their own numbers when trained on the page.
