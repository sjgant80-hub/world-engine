# World Engine: the claims, registered before the sealed run

This file is committed, with the seal (`SEAL.json`), before the run is made. The verdicts are worked out by
`src/claims.mjs` from the recorded run (`data/run.json`, and `data/speed.json` for W3), and the bars in that file are
the bars below. A claim that fails stays on the page, failed, in red. No bar is moved after the run.

## The design (frozen in `data/sealed-config.json`)

An image world model — a cell encoder and an action-conditioned predictor P(z_t, a_t) → ẑ_{t+1} — trained from scratch
with LeJEPA + SIGReg (λ = 0.02) on two-view transitions, the prediction held to the next state's views by the invariance
term, two steps unrolled, a slowness term (β = 0.3), batches grouped 16 stretches to a room. A text world model of the same
form on the same transitions, trained separately. A pixel world model (next frame by MSE, same residual-MLP form, same
steps) as the baseline. Latent MPC and pixel MPC: the same Cross-Entropy Method (256 sequences, 8 steps, 3 rounds, 24
elites), the same 24-step budget, the same 40 episodes per seed (goals 3 to 9 moves away, around walls and boxes).

**Fresh and sealed.** The map is "rooms", which the build was never tuned on (all development used "warehouse"); the model
seeds 5101, 5202, 5303 and every data salt were never used while building.

## The claims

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

## Reported, no bar

The predictor's error with the actions shuffled; the text world model's own W1 numbers; the pixel model's frame error
against "nothing changes"; a random walk on the same episodes; time per plan on the CPU in Node; R@5 and mutual 10-NN.

## What is not claimed

One sealed map and three seeds; other worlds get their own numbers when trained on the page.
