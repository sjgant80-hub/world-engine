### ▶ Live: **https://sjgant80-hub.github.io/world-engine/**

# World Engine

A world model you train in your own browser. It watches an agent act in a grid world, learns how each action changes
that world, then **plans inside its own head**: it imagines thousands of futures in its latent space on WebGPU, picks
the best, acts, looks again. Load your own world (a map and your own words for the things in it), train it in the tab,
watch it plan, and export the trained model and planner to run offline. Nothing leaves the tab.

## What a stranger does with it

1. **Pick a world or draw your own** — `#` wall, `.` floor, `A` agent, `c` light crate (slides when pushed), `B` heavy
   block (moves only with a run-up); name the things in your own words.
2. **Load the trained model** (built-in worlds) **or train one here** — live loss curve, then a held-out score against
   "nothing changes".
3. **Click a goal, press Plan and go** — the gold lines are the futures it imagined; race it against pixel planning.
4. **Export** — `Export the world model` (one JSON bundle: world, encoder, action predictor, pixel baseline, planner
   settings) or `Export an offline planner` (one HTML file with your model inside). Run a bundle from a terminal:

```powershell
node scripts/run-bundle.mjs world-model-warehouse.json 6 6
```

## The mechanism

* **Dynamic world** (`src/world.mjs`): physics with mass, momentum and collisions; every state rendered as a 16×16 image
  with its own lighting and sensor noise, and as a sentence in the user's words.
* **Action-conditioned latent predictor** (`src/predictor.mjs`): a cell encoder E(s_t) → z_t and a predictor
  P(z_t, a_t) → ẑ_{t+1}, trained with LeJEPA + SIGReg — the prediction is one more view of the next state, held to its
  real views by the invariance term; two steps unrolled; a slowness term; batches grouped by room.
* **Latent MPC** (`src/planner.mjs`): Cross-Entropy Method over 256 action sequences × 8 steps × 3 rounds. In the page the
  WHOLE planner runs on WebGPU (`page/cem-gpu.js`, round 2): every round (draw, imagine, score, rank, refit) in one
  submission, one readback per plan, checked round by round against the gated CPU kernel (counter-hash dice, f32 refit)
  before use. The baseline is the same planner over a pixel world model that has to imagine whole frames.
* **The text world model** reads a caption clause by clause (`clausify`, the clause reader, round 2): one shared network per
  clause, the codes summed, so clause order cannot matter. It never sees an image; W4 asks whether one rotation joins it to
  the image model.
* Forked byte for byte from [platonic-stitch](https://github.com/sjgant80-hub/platonic-stitch): `src/nn.mjs`,
  `src/jepa.mjs`, `src/kernel.mjs` (and the measurement half of `src/align.mjs`).

## The sealed runs

Claims W1–W4 written in `CLAIMS.md` and `src/claims.mjs`, frozen with the kernels, the run script and its config in
`SEAL.json`, then run. **Round 2** (seal `a552e4450607`, branch `round-2-seal`): the fresh primary on the `garden` map with
seeds 6101/6202/6303 is the verdict (`data/run.json`, `data/speed.json`); round 1's map, seeds and salts re-run with the
round-2 design beside it (`data/run-frozen.json`). **Round 1** (seal `e316f515dfae`, the `rooms` map) is kept as it was run in
`data/round-1/`. The live page re-judges every claim of both rounds in your tab, and a failed claim stays on it in red.

```powershell
node --test test/*.test.mjs               # every kernel, the page build, the ship gate
node scripts/seal.mjs --check             # nothing sealed has changed
node scripts/sealed-run.mjs all           # round 2's primary (9 jobs in parallel; data/run.json)
WE_CONFIG=data/sealed-config-frozen.json node scripts/sealed-run.mjs all   # the frozen comparable (bash)
node scripts/gates.mjs --witness <witness.mjs>   # the mutation gate, every kernel
node scripts/make-page.mjs                # rebuild index.html (CI demands it is the build)
```

## Credits

Powered by the Konomi architecture, created by Thomas Frumkin.
DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.

The objective is Balestriero and LeCun's LeJEPA (arXiv 2610.39302, as built in platonic-stitch); the plan-in-latent-space
design follows LeCun's world-model proposal. MIT licence, holder Simon Gant. Built by Kar. Supplied by AI Native Solutions.
