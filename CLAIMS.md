# World Engine: the claims, registered before each sealed run

This file is committed, with the seal (`SEAL.json`), before a run is made. The verdicts are worked out by `src/claims.mjs`
from the recorded run (`data/run.json`, and `data/speed.json` for W3), and the bars in that file are the bars below. A claim
that fails stays on the page, failed, in red. No bar is moved after a run, and no bar moved between rounds.

# Round 3 (registered before the round-3 run)

## What round 2 left red, and its measured cause

W1–W4 passed in round 2. The ledger kept one red: **neither world model carries the box layout** (linear read-out R² below 0
in every seed, image and text), so text → image retrieval of the exact state stayed at R@1 3.0 / 5.3 / 3.3%.

## What round 3's development measured (warehouse and a shaded warehouse only; never the sealed maps)

1. **The cause is the batch, not the world.** SIGReg spreads the latent only by what DIFFERS inside a batch. Round 2 grouped 16
   stretches to a room, so only the agent differed: the encoder carried the agent (image R² 0.73) and no boxes (−0.16). Batches of
   fresh rooms did the mirror image: boxes carried (0.29), the agent lost (−0.14), planning 1 goal of 16.
2. **The brief's candidate, a richer world alone, does not fix it.** With shade (floor where the camera cannot see a box; the
   sentence still names it) and round 2's training, the image carried the agent (0.59) and no boxes (−0.09).
3. **One encoder split in two halves carries both only weakly** (image agent 0.03–0.09, boxes 0.09–0.15; text nothing): the
   halves compete for one backbone. Holding halves equal across shared-factor views, and extra "same room / same agent" views,
   pulled the halves to one point (training collapsed); dropped.
4. **SIGReg collapses below about 32 stretches per spread set** (round 2's own step at batch 16 included): a split needs batch 64.
5. **Text carries the box layout as COORDINATES, not as filled cells.** Where rooms vary freely, the text model's box coordinates
   read out at R² 0.27–0.29 while "which cells are full" stays below 0; agent groups of 16 starve it. A text reader that writes
   each clause onto a learned map of cells did not change that; dropped.
6. **Twin encoders carry both, in both models** (two seeds): image agent 0.61 / 0.48, boxes 0.25 / 0.19 (cells; 0.32 of the boxes
   it can see in the shaded world); text agent 0.42 / 0.20 (cells; coordinates 0.58 / 0.47), boxes 0.28 / 0.27 (coordinates).
   Planning 5 / 16 and 7 / 16 (round 2's design there: 10 / 16). Retrieval through one rotation R@1 6.3 / 5.3% (round 2's
   design: 9.3% on one dev seed): the two models now carry the boxes in different forms.

## What round 3 changes (the substrate: the views each half of the latent is trained on)

**Twin encoders, each spread by its own view of the world** (`factorStep`, `makeTwinEncoder` in `src/predictor.mjs`). Each world
model (image and text alike) has an AGENT encoder (the first 16 latent dimensions) and a ROOM encoder (the other 16). A batch of 64
stretches is half room-grouped (16 to a room: only the agent differs) and half fresh rooms. The agent encoder is spread (SIGReg)
over the room-grouped stretches; the room encoder over the fresh ones; both hold each state's two views together, and the
predictor's imagined next state is one more view in both. The predictor, the planner, the pixel baseline and W1–W4's measures
are round 2's. The two models are still trained apart.

**A richer world** (`src/world.mjs`): shade cells (`~` in a map). A box standing in shade is invisible to the camera and named by
the sentence; the agent is always seen. The fresh primary is a shaded map, so the image and the sentence are genuinely different
observations of one state.

## The runs

**The primary (the verdict): fresh.** The yard map (8 shade cells, three light crates and one heavy block), never trained, tuned
or sealed on; model seeds 7101, 7202, 7303 and data salts 41/43/47/53, never used. `data/sealed-config.json`, record `data/run.json`.

**The ablation arm (reported, no bar): round 2's design on the same fresh world, seeds and salts** (image and text models). The
yard is a richer world, so this arm is also the brief's candidate alone. `data/sealed-config-r2design.json`, `data/run-r2design.json`.

**The frozen comparable (secondary, reported, not the verdict):** round 2's sealed primary (garden map, seeds 6101/6202/6303, salts
23/29/31/37) with round 3's design. `data/sealed-config-frozen.json`, `data/run-frozen.json`.

Everything not named above is round 2's design: CEM 256 × 8 × 3, 24 elites, a 24-step budget, 40 episodes per seed, goals 3 to 9
moves away, 300 held-out transitions, W4 on 300 validation and 300 test states, whitened features, k = 16, 3000 steps. The pixel
baseline trains with the same batch (64) and steps.

## The claims

**W1–W4: round 2's four claims, the same wording, the same bars** (above, under Round 2).

**W3, the protocol for round 3, named before the timing:** the live page, its own "Time both planners here" control (one warm-up
plan, then the median of 9), the yard model, in **Google Chrome** (the builder's browser) in a fresh, throwaway profile, headless,
driven over the DevTools protocol (`scripts/time-w3.mjs`). At least 10×. Reported, no bar: the browser's empty GPU round-trip and
how busy the machine was.

**W5 · Both world models carry the box layout, and still the agent** (the ledger's red). For the image model AND the text model,
in every seed: the box layout read out linearly from the encoder's features (ridge fitted on the 300 validation states, R² on the
300 test states) at R² ≥ 0.15, AND the agent at R² ≥ 0.3. Each is read in its two natural forms and the better counts: which cells
are full (for the image, the cells it can see) or the coordinates (each box's column and row, sorted per kind; the agent's).
Round 2's sealed run read the same way (`data/round-2/carries-r3-readout.json`): image boxes −0.074 / −0.068 / −0.048 (the better
form), text boxes −0.083 / −0.002 / 0.302 (coordinates in its third seed): round 2 fails W5.

**W6 · One rotation finds the exact state twice as often as round 2.** Text → image R@1 through W4's rotation at least twice round
2's sealed mean (3.0 / 5.3 / 3.3% → bar 7.8%), in every seed.

The bars of W5 and W6 were set after development on the warehouse maps and before anything was run on the yard.

## Reported, no bar

Every read-out in both forms, the box layout under shade, the ablation arm and the frozen comparable in full, W1's baselines, the
random walk, CPU time per plan.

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
