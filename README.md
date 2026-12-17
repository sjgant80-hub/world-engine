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
* **Latent MPC** (`src/planner.mjs`): Cross-Entropy Method over 256 action sequences × 8 steps × 3 rounds, rolled out in
  ONE WebGPU dispatch per round (`page/rollout-gpu.js`, checked against the gated CPU kernel before use). The baseline is
  the same planner over a pixel world model that has to imagine whole frames.
* Forked byte for byte from [platonic-stitch](https://github.com/sjgant80-hub/platonic-stitch): `src/nn.mjs`,
  `src/jepa.mjs`, `src/kernel.mjs` (and the measurement half of `src/align.mjs`).

## The sealed run

Claims W1–W4 written in `CLAIMS.md` and `src/claims.mjs`, frozen with the kernels, the run script and its config in
`SEAL.json`, then run on a map the build was never tuned on (`rooms`), three fresh model seeds. The record is
`data/run.json` (W1, W2, W4) and `data/speed.json` (W3, timed in a browser). The live page re-judges every claim in your
tab, and a failed claim stays on it in red.

```powershell
node --test test/*.test.mjs               # every kernel, the page build, the ship gate
node scripts/seal.mjs --check             # nothing sealed has changed
node scripts/sealed-run.mjs all           # the sealed run (9 jobs in parallel; data/run.json)
node scripts/gates.mjs --witness <witness.mjs>   # the mutation gate, every kernel
node scripts/make-page.mjs                # rebuild index.html (CI demands it is the build)
```

## Credits

Powered by the Konomi architecture, created by Thomas Frumkin.
DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.

The objective is Balestriero and LeCun's LeJEPA (arXiv 2610.39302, as built in platonic-stitch); the plan-in-latent-space
design follows LeCun's world-model proposal. MIT licence, holder Simon Gant. Built by Kar. Supplied by AI Native Solutions.
