// predictor.mjs — the WORLD MODEL. An encoder E (platonic-stitch's gated encoder, unchanged) turns an observation of the
// world into a latent z; an action-conditioned predictor P(z_t, a_t) → ẑ_{t+1} says what the world will look like, in latent
// space, after the action — without drawing a single pixel. Trained with the same LeJEPA + SIGReg machinery: the
// prediction is one more VIEW of the next state, held to the next state's encoded views by the invariance term, with
// SIGReg keeping the whole space from collapsing. Two steps are unrolled (P(P(z_t, a_t), a_{t+1}) is a view of s_{t+2}), so
// what the planner chains is what was trained.
// The baseline is a PIXEL world model: the same residual-MLP form, predicting the next 16×16 frame itself (MSE). Its
// planner has to draw every imagined step.
// Pure: the backend `be` supplies gemm (CPU here, WebGPU in the page); nothing here touches a DOM or a file.
import { mulberry32 } from './kernel.mjs';
import { makeEncoder, encoderForward, encoderBackward, encoderParams, makeMLP, mlpForward, mlpBackward, adamStep, zeroGrads, lrAt, makeEmbedding, embedLookup, embedBackward } from './nn.mjs';
import { lejepa, epGrid } from './jepa.mjs';
import { chain, randomState, renderImage, captionTokens, makeLook, imgDim, vocabOf, MAX_LEN, MAX_BOXES, N_ACTIONS, CELL, PAD, EOS } from './world.mjs';

export const DEFAULTS = { hidden: 256, feat: 64, projHidden: 64, k: 32, embDim: 12, predHidden: 128, pixHidden: 256, standardize: true, patch: true, patchDim: 8, group: 8, mix: 0, cross: 0, clauses: false, clauseLen: 16, clauseHidden: 64, clauseDim: 32, factor: 0, twin: false };
// A camera frame is standardised before the encoder sees it (zero mean, unit spread per frame), as an image pipeline does: the
// light level and contrast of the room are nuisance, the layout is the signal.
function standardize(px) {
  const n = px.length; let mu = 0; for (let i = 0; i < n; i++) mu += px[i]; mu /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (px[i] - mu) ** 2; const sd = Math.sqrt(v / n) || 1;
  const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = (px[i] - mu) / sd;
  return out;
}

// The image encoder sees the frame as a grid of CELLS (each 2×2 pixels × RGB = 12 numbers), embedded by ONE small layer
// shared by every cell — what a word embedding is to a sentence — and the backbone reads the cell codes in place. So "an agent
// is here" is learned once and recognised in all 64 places. patchify: row-major pixels → cell-major rows.
function patchify(px, W, H) {
  const out = new Float32Array(px.length), PW = W * CELL;
  let o = 0;
  for (let cy = 0; cy < H; cy++) for (let cx = 0; cx < W; cx++) for (let dy = 0; dy < CELL; dy++) for (let dx = 0; dx < CELL; dx++) for (let ch = 0; ch < 3; ch++) out[o++] = px[((cy * CELL + dy) * PW + cx * CELL + dx) * 3 + ch];
  return out;
}
function makePatchEncoder(spec, seed) {
  const rng = mulberry32(seed), C = spec.W * spec.H, cellDim = CELL * CELL * 3;
  return { spec, C, cellDim, patch: makeMLP(rng, [cellDim, spec.patchDim], true), backbone: makeMLP(rng, [C * spec.patchDim, spec.hidden, spec.feat], true), proj: makeMLP(rng, [spec.feat, spec.projHidden, spec.k], false) };
}
// THE CLAUSE READER (round 2, W4). A caption is a few clauses ("the robot is at row 5 column two moving east", "a crate at column
// three row 6") in any order, each said many ways. A flat network over 48 fixed token slots cannot tie "column three" to "the
// robot" when the phrase moves; round 1's text model carried neither the agent's cell nor the boxes (linear read-out R² ≈ 0).
// So the text encoder reads as the image encoder does: ONE small network shared by every clause (what the cell layer is to
// the image) turns a clause into a code of what is where, and the codes are SUMMED, so clause order cannot matter and the
// number of boxes still shows. clausify: token rows → C clauses × CL tokens (PAD-filled) and which clauses are there.
function clausify(ids, andId, n, L, C, CL) {
  const T = new Int32Array(n * C * CL).fill(PAD), on = new Uint8Array(n * C);
  for (let b = 0; b < n; b++) {
    let c = 0, t = 0;
    for (let i = 0; i < L; i++) {
      const w = ids[b * L + i];
      if (w === PAD || w === EOS) break;
      if (w === andId) { if (t > 0) { c++; t = 0; } if (c >= C) break; continue; }
      if (t < CL) T[(b * C + c) * CL + t] = w;
      t++; on[b * C + c] = 1;
    }
  }
  return { T, on };
}
function makeClauseEncoder(spec, seed) {
  const rng = mulberry32(seed);
  return { spec, emb: makeEmbedding(rng, spec.vocab, spec.embDim), clause: makeMLP(rng, [spec.clauseLen * spec.embDim, spec.clauseHidden, spec.clauseDim], true),
    backbone: makeMLP(rng, [spec.clauseDim, spec.hidden, spec.feat], true), proj: makeMLP(rng, [spec.feat, spec.projHidden, spec.k], false) };
}
async function clauseFwd(be, enc, X, n) {
  const sp = enc.spec, C = sp.clauses, CL = sp.clauseLen, cd = sp.clauseDim, { T, on } = clausify(X, sp.and, n, sp.seqLen, C, CL);
  const cf = await mlpForward(be, enc.clause, embedLookup(enc.emb, T, n * C, CL), n * C), pool = new Float32Array(n * cd);
  for (let r = 0; r < n * C; r++) if (on[r]) { const b = Math.floor(r / C); for (let j = 0; j < cd; j++) pool[b * cd + j] += cf.out[r * cd + j]; }
  const bb = await mlpForward(be, enc.backbone, pool, n), pj = await mlpForward(be, enc.proj, bb.out, n);
  return { h: bb.out, z: pj.out, T, on, cf, bb, pj };
}
async function clauseBwd(be, enc, cache, dz, n) {
  const sp = enc.spec, C = sp.clauses, CL = sp.clauseLen, cd = sp.clauseDim;
  const dH = await mlpBackward(be, enc.proj, cache.pj, dz, n, true), dPool = await mlpBackward(be, enc.backbone, cache.bb, dH, n, true), dC = new Float32Array(n * C * cd);
  for (let r = 0; r < n * C; r++) if (cache.on[r]) { const b = Math.floor(r / C); dC.set(dPool.subarray(b * cd, (b + 1) * cd), r * cd); }
  const dE = await mlpBackward(be, enc.clause, cache.cf, dC, n * C, true);
  embedBackward(enc.emb, cache.T, dE, n * C, CL);
}
// THE TWIN ENCODER (round 3). Two encoders of the same kind read the same observation: the AGENT encoder, whose code is the first
// spec.a.k latent dimensions, and the ROOM encoder, whose code is the rest. Their features sit side by side (spec.feat = both),
// so everything downstream (the predictor, the planner, the read-outs, the bundle) sees one encoder. Round 3's development:
// one shared encoder split in two halves carried both factors only weakly (the halves compete for one backbone); two networks
// do not share a backbone to compete for.
function makeTwinEncoder(spec, seed) { return { spec, a: buildEncoder(spec.a, seed), l: buildEncoder(spec.l, seed * 7 + 3) }; }
function sideBySide(A, da, Bm, db, n) { const o = new Float32Array(n * (da + db)); for (let i = 0; i < n; i++) { o.set(A.subarray(i * da, (i + 1) * da), i * (da + db)); o.set(Bm.subarray(i * db, (i + 1) * db), i * (da + db) + da); } return o; }
async function twinFwd(be, enc, X, n) {
  const fa = await encFwd(be, enc.a, X, n), fl = await encFwd(be, enc.l, X, n), sa = enc.spec.a, sl = enc.spec.l;
  return { h: sideBySide(fa.h, sa.feat, fl.h, sl.feat, n), z: sideBySide(fa.z, sa.k, fl.z, sl.k, n), fa, fl };
}
async function twinBwd(be, enc, X, cache, dz, n) {
  const ka = enc.spec.a.k, kl = enc.spec.l.k, da = new Float32Array(n * ka), dl = new Float32Array(n * kl);
  for (let i = 0; i < n; i++) { da.set(dz.subarray(i * (ka + kl), i * (ka + kl) + ka), i * ka); dl.set(dz.subarray(i * (ka + kl) + ka, (i + 1) * (ka + kl)), i * kl); }
  await encBwd(be, enc.a, X, cache.fa, da, n); await encBwd(be, enc.l, X, cache.fl, dl, n);
  return null;
}
// one interface over every encoder kind: nn.mjs's (image MLP, text embedding + MLP), the cell encoder, the clause reader, the twin
async function encFwd(be, enc, X, n) {
  if (enc.spec.kind === 'twin') return twinFwd(be, enc, X, n);
  if (enc.spec.kind === 'clauses') return clauseFwd(be, enc, X, n);
  if (enc.spec.kind !== 'patch') return encoderForward(be, enc, X, n, true);
  const P = await mlpForward(be, enc.patch, X, n * enc.C), bb = await mlpForward(be, enc.backbone, P.out, n), pj = await mlpForward(be, enc.proj, bb.out, n);
  return { h: bb.out, z: pj.out, P, bb, pj };
}
async function encBwd(be, enc, X, cache, dz, n) {
  if (enc.spec.kind === 'twin') return twinBwd(be, enc, X, cache, dz, n);
  if (enc.spec.kind === 'clauses') return clauseBwd(be, enc, cache, dz, n);
  if (enc.spec.kind !== 'patch') return encoderBackward(be, enc, X, cache, dz, null, n);
  const dH = await mlpBackward(be, enc.proj, cache.pj, dz, n, true), dP = await mlpBackward(be, enc.backbone, cache.bb, dH, n, true);
  await mlpBackward(be, enc.patch, cache.P, dP, n * enc.C, false);
  return null;
}
function encParams(enc) {
  if (enc.spec.kind === 'twin') return [...encParams(enc.a), ...encParams(enc.l)];
  if (enc.spec.kind === 'clauses') return [...[enc.clause, enc.backbone, enc.proj].flatMap(mlpParams), { w: enc.emb.E, g: enc.emb.gE, decay: false }];
  return enc.spec.kind === 'patch' ? [enc.patch, enc.backbone, enc.proj].flatMap(mlpParams) : encoderParams(enc);
}
function buildEncoder(spec, seed) { return spec && spec.kind === 'twin' ? (spec.a && spec.l && spec.a.kind === spec.l.kind && spec.a.kind !== 'twin' && spec.feat === spec.a.feat + spec.l.feat && spec.k === spec.a.k + spec.l.k ? makeTwinEncoder(spec, seed) : null) : spec && spec.kind === 'patch' ? makePatchEncoder(spec, seed) : spec && spec.kind === 'clauses' ? makeClauseEncoder(spec, seed) : makeEncoder(spec, seed); }

// ---- the models ------------------------------------------------------------------------------------------------------
function mlpParams(mlp) { const ps = []; for (const L of mlp.layers) { ps.push({ w: L.W, g: L.gW, decay: true }); ps.push({ w: L.b, g: L.gb, decay: false }); } return ps; }
// FACTOR VIEWS (round 3): the first `factor` latent dimensions are the AGENT half, the rest the ROOM half; 0 = off. A share that
// leaves either half empty is off.
function factorDims(f, k) { return Number.isInteger(f) && f > 0 && f < k ? f : 0; }
// newWorldModel(world, 'image' | 'text', seed, cfg) → { modality, enc, pred, k, vocab }
function newWorldModel(m, modality, seed, cfg) {
  const c = { ...DEFAULTS, ...(cfg || {}) }, vocab = vocabOf(m);
  const spec = modality === 'text'
    ? c.clauses ? { kind: 'clauses', vocab: vocab.length, seqLen: MAX_LEN, embDim: c.embDim, clauseLen: c.clauseLen, clauses: 1 + MAX_BOXES, and: vocab.indexOf('and'), clauseHidden: c.clauseHidden, clauseDim: c.clauseDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
      : { kind: 'text', vocab: vocab.length, seqLen: MAX_LEN, embDim: c.embDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
    : c.patch ? { kind: 'patch', W: m.W, H: m.H, patchDim: c.patchDim, hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k }
      : { kind: 'image', inDim: imgDim(m), hidden: c.hidden, feat: c.feat, projHidden: c.projHidden, k: c.k };
  // twin (round 3): the agent and room halves of the latent each get an encoder of their own
  const kA = factorDims(c.factor, c.k), twin = c.twin === true && kA > 0 && modality !== 'pixel';
  const enc = buildEncoder(twin ? { kind: 'twin', a: { ...spec, k: kA }, l: { ...spec, k: c.k - kA }, feat: 2 * spec.feat, k: c.k } : spec, seed);
  const pred = makeMLP(mulberry32(seed * 977 + 5), [c.k + N_ACTIONS, c.predHidden, c.predHidden, c.k], false);
  return { modality: modality === 'text' ? 'text' : 'image', enc, pred, k: c.k, vocab: modality === 'text' ? vocab : null, std: modality !== 'text' && c.standardize !== false, group: c.group, mix: c.mix, cross: c.cross, factor: modality === 'text' || modality === 'image' ? factorDims(c.factor, c.k) : 0 };
}
function newPixelModel(m, seed, cfg) {
  const c = { ...DEFAULTS, ...(cfg || {}) }, D = imgDim(m);
  return { modality: 'pixel', D, pred: makeMLP(mulberry32(seed * 131 + 7), [D + N_ACTIONS, c.pixHidden, D], false) };
}
// [z | one-hot(a)] rows
function withActions(Z, actions, B, k) {
  const X = new Float32Array(B * (k + N_ACTIONS));
  for (let b = 0; b < B; b++) { X.set(Z.subarray(b * k, (b + 1) * k), b * (k + N_ACTIONS)); const a = actions[b]; if (a >= 0 && a < N_ACTIONS) X[b * (k + N_ACTIONS) + k + a] = 1; }
  return X;
}
// one imagined step: ẑ = z + P([z, a]) (residual: "nothing happens" is the easy default, change is what is learned)
async function predict(be, mlp, Z, actions, B, k) {
  const X = withActions(Z, actions, B, k), f = await mlpForward(be, mlp, X, B), out = new Float32Array(B * k);
  for (let i = 0; i < B * k; i++) out[i] = Z[i] + f.out[i];
  return { out, f, B, k };
}
async function predictBackward(be, mlp, cache, dOut) {
  const { B, k } = cache, dX = await mlpBackward(be, mlp, cache.f, dOut, B, true), dZ = new Float32Array(B * k), w = k + N_ACTIONS;
  for (let b = 0; b < B; b++) for (let j = 0; j < k; j++) dZ[b * k + j] = dOut[b * k + j] + dX[b * w + j];
  return dZ;
}

// ---- data: stretches of experience, each state observed twice (two good views) ------------------------------------------
// rows are view-major per time: block (t, v) holds rows [(2t + v)·B, (2t + v + 1)·B)
// what an image encoder is shown of a frame: standardised (if the model does), and in cells (if its encoder reads cells)
function prep(m, model, px) { const a = model.std ? standardize(px) : px; return model.enc && model.enc.spec.kind === 'patch' ? patchify(a, m.W, m.H) : a; }
function transitionBatch(m, model, B, rng) {
  const modality = model.modality, vocab = model.vocab, per = Math.max(1, model.group || 1);
  // `group` stretches share one room layout (boxes where they are, the agent somewhere else in it): within a batch the agent is
  // then what differs, so the encoder must see it to keep the batch spread (SIGReg). `mix` (round 2): that share of the batch
  // is instead one stretch per fresh room. `cross` (round 2): that share is grouped the OTHER way — `group` stretches share one
  // AGENT (cell, heading, load) in rooms that differ — so within those groups only the boxes differ, and the encoder must see them.
  const fresh = Math.max(0, Math.min(B, Math.round(B * (model.mix > 0 ? model.mix : 0)))), cross = Math.max(0, Math.min(B - fresh, Math.round(B * (model.cross > 0 ? model.cross : 0)))), rooms = B - fresh - cross;
  let room = null;
  const chains = Array.from({ length: B }, (_, b) => {
    if (per === 1 || b >= B - fresh) return chain(m, rng, 2);
    if (b < rooms) { if (b % per === 0) room = randomState(m, rng); return chain(m, rng, 2, room); }
    if ((b - rooms) % per === 0) room = randomState(m, rng);
    return chain(m, rng, 2, room, 'agent');
  }), a0 = new Int32Array(B), a1 = new Int32Array(B);
  chains.forEach((c, b) => { a0[b] = c.actions[0]; a1[b] = c.actions[1]; });
  const dim = modality === 'text' ? MAX_LEN : imgDim(m), X = modality === 'text' ? new Int32Array(6 * B * dim) : new Float32Array(6 * B * dim);
  for (let t = 0; t < 3; t++) for (let v = 0; v < 2; v++) for (let b = 0; b < B; b++) {
    const s = chains[b].states[t], row = modality === 'text' ? captionTokens(m, s, rng, vocab) : prep(m, model, renderImage(m, s, rng));
    X.set(row, ((2 * t + v) * B + b) * dim);
  }
  return { X, a0, a1, chains };
}

// ---- training ----------------------------------------------------------------------------------------------------------
// SLOWNESS: one step of the world is a short way in latent space (β · mean ‖z̄_t − z̄_{t+1}‖² over consecutive states, z̄ the
// mean of a state's two views). SIGReg keeps the space spread, so distance in z comes to track steps in the world: what the
// planner's cost needs. Adds its gradient into dz; returns its value.
function slowness(blk, dz, n, beta) {
  let slow = 0;
  if (!(beta > 0)) return 0;
  for (let t = 0; t < 2; t++) {
    const a1v = blk(t, 0), a2v = blk(t, 1), b1v = blk(t + 1, 0), b2v = blk(t + 1, 1);
    for (let i = 0; i < n; i++) {
      const d = 0.5 * (a1v[i] + a2v[i]) - 0.5 * (b1v[i] + b2v[i]), g = beta * d / n;
      slow += beta * d * d / (2 * n);
      dz[(2 * t) * n + i] += 0.5 * g; dz[(2 * t + 1) * n + i] += 0.5 * g; dz[(2 * t + 2) * n + i] -= 0.5 * g; dz[(2 * t + 3) * n + i] -= 0.5 * g;
    }
  }
  return slow;
}
// THE FACTOR STEP (round 3, the box layout). Round 2 grouped each batch 16 stretches to a room, so within a batch the agent was
// what differed and SIGReg spread the latent by the agent alone: nothing ever asked the encoder where the boxes are (linear
// read-out R² < 0 in every seed). Development measured the mirror image: batches of fresh rooms make the encoder carry the boxes
// and lose the agent (planning collapses). One latent spread by one kind of batch carries one factor.
// So the latent is SPLIT and each half is spread by the batch that asks for it. The first `factor` dimensions are the AGENT half,
// the rest the ROOM half (with `twin`, each half has an encoder of its own). The batch is part room-grouped (`group` stretches
// share a room: only the agent differs) and part FRESH (`mix`: one stretch per fresh room) or agent-grouped (`cross`).
//  · the AGENT half is spread (SIGReg) over the room-grouped stretches (over the rest only when there are none);
//  · the ROOM half is spread over the fresh and the agent-grouped stretches. Development: the text model carries the boxes only
//    where rooms vary freely; agent groups of 16 starve it;
//  · both halves hold every state's two views together, and the predictor's imagined view of the next state is one more view in
//    BOTH halves (it must say where the agent goes AND where a pushed box slides); slowness as before.
// SIGReg needs enough stretches: below about 32 a set collapses to one point (development, round 2's step included), so a factor
// run uses a batch of 64.
async function factorStep(be, model, m, rng, opt) {
  const B = opt.batch, k = model.k, kA = model.factor, kL = k - kA, enc = model.enc, o = { lambda: opt.lambda, rng, slices: opt.slices, grid: opt.grid };
  const fresh = Math.max(0, Math.min(B, Math.round(B * (model.mix > 0 ? model.mix : 0))));
  const cross = Math.max(0, Math.min(B - fresh, Math.round(B * (model.cross > 0 ? model.cross : 0)))), rooms = B - fresh - cross;
  const { X, a0, a1 } = transitionBatch(m, model, B, rng);
  const f = await encFwd(be, enc, X, 6 * B), z = f.z, n = B * k, blk = (r) => z.subarray(r * n, (r + 1) * n);
  const zbar = new Float32Array(n); for (let i = 0; i < n; i++) zbar[i] = 0.5 * (blk(0)[i] + blk(1)[i]);
  const p1 = await predict(be, model.pred, zbar, a0, B, k), p2 = await predict(be, model.pred, p1.out, a1, B, k);
  const dz = new Float32Array(6 * n), dP = [new Float32Array(n), new Float32Array(n)];
  const src = (v) => (typeof v === 'number' ? blk(v) : v.z), dst = (v) => (typeof v === 'number' ? dz.subarray(v * n, (v + 1) * n) : dP[v.p]);
  // the rows `items` of the views named, cut to dims [a, a + w), view-major; and the way back
  const cut = (views, items, a, w) => { const Z = new Float32Array(views.length * items.length * w); views.forEach((v, i) => { const S = src(v); items.forEach((b, r) => { for (let j = 0; j < w; j++) Z[(i * items.length + r) * w + j] = S[b * k + a + j]; }); }); return Z; };
  const put = (views, items, a, w, g) => views.forEach((v, i) => { const D = dst(v); items.forEach((b, r) => { for (let j = 0; j < w; j++) D[b * k + a + j] += g[(i * items.length + r) * w + j]; }); });
  // stretches are laid out rooms, then agent groups, then fresh rooms (transitionBatch)
  const R = Array.from({ length: rooms }, (_, b) => b), others = Array.from({ length: B - rooms }, (_, b) => rooms + b);
  let loss = 0, inv = 0, sig = 0, terms = 0;
  const spread = (views, items, a, w) => { if (items.length < 2) return; const L = lejepa(cut(views, items, a, w), items.length, views.length, w, o); put(views, items, a, w, L.grad); loss += L.loss; inv += L.inv; sig += L.sig; terms++; };
  for (let t = 0; t < 3; t++) {
    const views = [2 * t, 2 * t + 1, ...(t === 0 ? [] : [{ p: t - 1, z: t === 1 ? p1.out : p2.out }])];
    spread(views, R.length ? R : others, 0, kA);
    spread(views, others.length ? others : R, kA, kL);
  }
  const slow = slowness((t, v) => blk(2 * t + v), dz, n, opt.slow);
  const back2 = await predictBackward(be, model.pred, p2, dP[1]);
  for (let i = 0; i < n; i++) dP[0][i] += back2[i];
  const dzbar = await predictBackward(be, model.pred, p1, dP[0]);
  for (let i = 0; i < n; i++) { dz[i] += 0.5 * dzbar[i]; dz[n + i] += 0.5 * dzbar[i]; }
  await encBwd(be, enc, X, f, dz, 6 * B);
  // objective: the sum the gradient above is the gradient of (every spread term, and slowness)
  return { loss: loss / Math.max(1, terms) + slow, inv: inv / Math.max(1, terms), sig: sig / Math.max(1, terms), slow, objective: loss + slow };
}
// One step of the latent world model. Returns { loss, inv, sig } of the three LeJEPA terms (now, next, next-but-one).
async function latentStep(be, model, m, rng, opt) {
  const B = opt.batch, k = model.k, enc = model.enc, grid = opt.grid;
  const { X, a0, a1 } = transitionBatch(m, model, B, rng);
  const f = await encFwd(be, enc, X, 6 * B), z = f.z, blk = (t, v) => z.subarray((2 * t + v) * B * k, (2 * t + v + 1) * B * k);
  const zbar = new Float32Array(B * k); const z00 = blk(0, 0), z01 = blk(0, 1);
  for (let i = 0; i < B * k; i++) zbar[i] = 0.5 * (z00[i] + z01[i]);
  const p1 = await predict(be, model.pred, zbar, a0, B, k), p2 = await predict(be, model.pred, p1.out, a1, B, k);
  const stack = (a, b, c) => { const o = new Float32Array((c ? 3 : 2) * B * k); o.set(a, 0); o.set(b, B * k); if (c) o.set(c, 2 * B * k); return o; };
  const o = { lambda: opt.lambda, rng, slices: opt.slices, grid }, stage = opt.stage || 'joint';
  // stage 'encoder': the encoder alone (good views + slowness + SIGReg on every time step); stage 'predictor': the encoder is
  // frozen and only the predictor learns, its imagined view held to the frozen views of the next state; 'joint': both at once
  if (stage === 'encoder') {
    const Ls = [0, 1, 2].map((t) => lejepa(stack(blk(t, 0), blk(t, 1)), B, 2, k, o)), dz = new Float32Array(6 * B * k), n = B * k;
    Ls.forEach((L, t) => dz.set(L.grad, 2 * t * n));
    const slow = slowness(blk, dz, n, opt.slow);
    await encBwd(be, enc, X, f, dz, 6 * B);
    return { loss: Ls.reduce((a, L) => a + L.loss, 0) / 3 + slow, inv: Ls.reduce((a, L) => a + L.inv, 0) / 3, sig: Ls.reduce((a, L) => a + L.sig, 0) / 3, slow };
  }
  const L0 = lejepa(stack(blk(0, 0), blk(0, 1)), B, 2, k, o), L1 = lejepa(stack(blk(1, 0), blk(1, 1), p1.out), B, 3, k, o), L2 = lejepa(stack(blk(2, 0), blk(2, 1), p2.out), B, 3, k, o);
  const dz = new Float32Array(6 * B * k), n = B * k;
  dz.set(L0.grad, 0);
  dz.set(L1.grad.subarray(0, 2 * n), 2 * n); dz.set(L2.grad.subarray(0, 2 * n), 4 * n);
  const slow = stage === 'predictor' ? 0 : slowness(blk, dz, n, opt.slow);
  const dP2 = L2.grad.slice(2 * n), dP1 = L1.grad.slice(2 * n);
  const back2 = await predictBackward(be, model.pred, p2, dP2);
  for (let i = 0; i < n; i++) dP1[i] += back2[i];
  const dzbar = await predictBackward(be, model.pred, p1, dP1);
  if (stage === 'predictor') return { loss: (L1.inv + L2.inv) / 2, inv: (L1.inv + L2.inv) / 2, sig: (L1.sig + L2.sig) / 2, slow: 0 };
  for (let i = 0; i < n; i++) { dz[i] += 0.5 * dzbar[i]; dz[n + i] += 0.5 * dzbar[i]; }
  await encBwd(be, enc, X, f, dz, 6 * B);
  return { loss: (L0.loss + L1.loss + L2.loss) / 3 + slow, inv: (L1.inv + L2.inv) / 2, sig: (L0.sig + L1.sig + L2.sig) / 3, slow };
}
// One step of the pixel world model: next frame and the one after, under one light (a video), mean squared error.
async function pixelStep(be, model, m, rng, opt) {
  const B = opt.batch, D = model.D, x = [0, 1, 2].map(() => new Float32Array(B * D)), a0 = new Int32Array(B), a1 = new Int32Array(B);
  for (let b = 0; b < B; b++) {
    const c = chain(m, rng, 2), look = makeLook(rng);
    a0[b] = c.actions[0]; a1[b] = c.actions[1];
    for (let t = 0; t < 3; t++) x[t].set(renderImage(m, c.states[t], rng, look), b * D);
  }
  const p1 = await predict(be, model.pred, x[0], a0, B, D), p2 = await predict(be, model.pred, p1.out, a1, B, D);
  const d1 = new Float32Array(B * D), d2 = new Float32Array(B * D), nn = B * D;
  let loss = 0;
  for (let i = 0; i < nn; i++) { const e1 = p1.out[i] - x[1][i], e2 = p2.out[i] - x[2][i]; loss += (e1 * e1 + e2 * e2) / (2 * nn); d1[i] = e1 / nn; d2[i] = e2 / nn; }
  const back2 = await predictBackward(be, model.pred, p2, d2);
  for (let i = 0; i < nn; i++) d1[i] += back2[i];
  await predictBackward(be, model.pred, p1, d1);
  return { loss, inv: loss, sig: 0 };
}
// train(be, model, world, cfg, hooks) — cfg: { steps, batch, lr, lambda, slices, seed }. hooks.onStep(step, info) may return
// false to stop early (the page's Stop button). Deterministic given the seed.
async function train(be, model, m, cfg, hooks) {
  const c = { steps: 1500, batch: 32, lr: 1e-3, lambda: 0.02, slices: 32, seed: 1, slow: 0, ...(cfg || {}) }, h = hooks || {};
  const rng = mulberry32(c.seed * 7919 + 13), grid = epGrid();
  // c.encoderFirst ∈ [0, 1): that share of the steps trains the encoder alone, the rest trains the predictor on the frozen encoder
  const pixel = model.modality === 'pixel', split = pixel ? 0 : Math.floor(Math.max(0, Math.min(0.95, c.encoderFirst || 0)) * c.steps);
  const encPs = pixel ? [] : encParams(model.enc), predPs = mlpParams(model.pred);
  const log = [];
  for (let s = 1; s <= c.steps; s++) {
    const stage = pixel ? 'pixel' : split === 0 ? 'joint' : s <= split ? 'encoder' : 'predictor';
    const params = stage === 'encoder' ? encPs : stage === 'predictor' || stage === 'pixel' ? predPs : [...encPs, ...predPs];
    const local = stage === 'encoder' ? s : stage === 'predictor' ? s - split : s, total = stage === 'encoder' ? split : stage === 'predictor' ? c.steps - split : c.steps;
    zeroGrads(params);
    const info = pixel ? await pixelStep(be, model, m, rng, c) : model.factor > 0 && stage === 'joint' ? await factorStep(be, model, m, rng, { ...c, grid }) : await latentStep(be, model, m, rng, { ...c, grid, stage });
    adamStep(params, local, { lr: lrAt(local - 1, total, c.lr), wd: 0.05, clip: 1 });
    if (s % 25 === 0 || s === 1) log.push({ step: s, loss: info.loss, inv: info.inv, sig: info.sig, slow: info.slow || 0 });
    if (h.onStep && (await h.onStep(s, info)) === false) break;
  }
  return log;
}

// ---- reading the model ---------------------------------------------------------------------------------------------------
// encode(be, model, X, n) → { z: n×k, h: n×feat }
async function encode(be, model, X, n) {
  const f = await encFwd(be, model.enc, X, n);
  return { z: f.z, h: f.h };
}
function observe(m, model, s, rng, look) { return model.modality === 'text' ? captionTokens(m, s, rng, model.vocab) : prep(m, model, renderImage(m, s, rng, look)); }
// A fixed set of held-out transitions for a seed: each s_t and s_{t+1} observed twice, fresh views.
function heldOut(m, seed, n) {
  const rng = mulberry32(seed), items = [];
  for (let i = 0; i < n; i++) { const c = chain(m, rng, 1); items.push({ s0: c.states[0], a: c.actions[0], s1: c.states[1], r: rng() * 1e9 >>> 0 }); }
  return items;
}
// How well does the predictor know what an action does? Mean squared error per latent dimension on held-out transitions,
// against two baselines that need no learning: COPY (nothing changes, ẑ = z_t) and a RANDOM predictor (same form, untrained),
// and against itself with the actions SHUFFLED (does it use the action at all?).
async function predictionError(be, model, m, items, seed) {
  const n = items.length, k = model.k, rng = mulberry32(seed || 7), dim = model.modality === 'text' ? MAX_LEN : imgDim(m);
  const mk = () => (model.modality === 'text' ? new Int32Array(2 * n * dim) : new Float32Array(2 * n * dim));
  const X0 = mk(), X1 = mk();
  items.forEach((it, i) => { for (let v = 0; v < 2; v++) { X0.set(observe(m, model, it.s0, rng), (v * n + i) * dim); X1.set(observe(m, model, it.s1, rng), (v * n + i) * dim); } });
  const z0 = (await encode(be, model, X0, 2 * n)).z, z1 = (await encode(be, model, X1, 2 * n)).z, zt = new Float32Array(n * k), zn = new Float32Array(n * k);
  for (let i = 0; i < n * k; i++) { zt[i] = 0.5 * (z0[i] + z0[n * k + i]); zn[i] = 0.5 * (z1[i] + z1[n * k + i]); }
  const acts = Int32Array.from(items.map((it) => it.a)), shuffled = Int32Array.from(acts);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]; }
  const mse = (P) => { let s = 0; for (let i = 0; i < n * k; i++) s += (P[i] - zn[i]) ** 2; return s / (n * k); };
  const trained = mse((await predict(be, model.pred, zt, acts, n, k)).out);
  const random = mse((await predict(be, makeMLP(mulberry32((seed || 7) * 31 + 3), [k + N_ACTIONS, model.pred.layers[0].nOut, model.pred.layers[0].nOut, k], false), zt, acts, n, k)).out);
  const shuffledErr = mse((await predict(be, model.pred, zt, shuffled, n, k)).out);
  let varSum = 0; for (let j = 0; j < k; j++) { let mu = 0; for (let i = 0; i < n; i++) mu += zn[i * k + j]; mu /= n; for (let i = 0; i < n; i++) varSum += (zn[i * k + j] - mu) ** 2 / n; }
  return { trained, copy: mse(zt), random, shuffled: shuffledErr, variance: varSum / k, n };
}
// the same for the pixel model, in pixels (one light per transition, as it was trained)
async function pixelError(be, model, m, items, seed) {
  const n = items.length, D = model.D, rng = mulberry32(seed || 7), x0 = new Float32Array(n * D), x1 = new Float32Array(n * D);
  items.forEach((it, i) => { const look = makeLook(rng); x0.set(renderImage(m, it.s0, rng, look), i * D); x1.set(renderImage(m, it.s1, rng, look), i * D); });
  const acts = Int32Array.from(items.map((it) => it.a)), P = (await predict(be, model.pred, x0, acts, n, D)).out;
  let a = 0, b = 0; for (let i = 0; i < n * D; i++) { a += (P[i] - x1[i]) ** 2; b += (x0[i] - x1[i]) ** 2; }
  return { trained: a / (n * D), copy: b / (n * D), n };
}

// ---- save / load: the trained world model as plain JSON (float32 weights as base64) ----------------------------------------
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function bytesToB64(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i += 3) {
    const a = u8[i], b = i + 1 < u8.length ? u8[i + 1] : 0, c = i + 2 < u8.length ? u8[i + 2] : 0, n = (a << 16) | (b << 8) | c;
    out += B64[(n >> 18) & 63] + B64[(n >> 12) & 63] + (i + 1 < u8.length ? B64[(n >> 6) & 63] : '=') + (i + 2 < u8.length ? B64[n & 63] : '=');
  }
  return out;
}
export function b64ToF32(s) {
  const str = typeof s === 'string' ? s.replace(/=+$/, '') : '', u = new Uint8Array(Math.floor(str.length * 3 / 4));
  let o = 0, buf = 0, bits = 0;
  for (let i = 0; i < str.length; i++) { const v = B64.indexOf(str[i]); if (v < 0) return new Float32Array(0); buf = ((buf << 6) | v) & 0xffffff; bits += 6; if (bits >= 8) { bits -= 8; u[o++] = (buf >> bits) & 255; } }
  const f = new Float32Array(o >> 2); new Uint8Array(f.buffer).set(u.subarray(0, f.length * 4)); return f;
}
const f32 = (a) => bytesToB64(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
const worldJSON = (m) => ({ W: m.W, H: m.H, walls: Array.from(m.walls), ...(m.shade && m.shade.some((v) => v) ? { shade: Array.from(m.shade) } : {}), mass: Array.from(m.mass), start: Array.from(m.start), names: m.names });
export function worldFromJSON(j) {
  if (!j || !Number.isInteger(j.W) || !Number.isInteger(j.H) || !Array.isArray(j.walls) || j.walls.length !== j.W * j.H || !Array.isArray(j.mass) || !Array.isArray(j.start) || j.start.length !== 4 + 2 * j.mass.length) return null;
  // shade (round 3) is optional: a bundle made before it has none; one given must cover the map
  if (j.shade !== undefined && (!Array.isArray(j.shade) || j.shade.length !== j.W * j.H)) return null;
  return { W: j.W, H: j.H, walls: Uint8Array.from(j.walls), shade: j.shade ? Uint8Array.from(j.shade) : new Uint8Array(j.W * j.H), mass: j.mass.slice(), start: Int16Array.from(j.start), names: j.names };
}
// bundle = the world, the encoder, the predictor, the planner settings and (optionally) the pixel baseline: everything needed
// to plan offline, on any machine, with the same kernels.
function toBundle(m, model, planner, extra) {
  const b = { format: 'world-engine-bundle/1', world: worldJSON(m), modality: model.modality, k: model.k, vocab: model.vocab, spec: model.enc.spec,
    std: !!model.std, encoder: encParams(model.enc).map((p) => f32(p.w)), predictor: { dims: [model.pred.layers[0].nIn, ...model.pred.layers.map((L) => L.nOut)], weights: mlpParams(model.pred).map((p) => f32(p.w)) },
    planner: planner || null };
  return extra ? { ...b, ...extra } : b;
}
function fromBundle(b) {
  // anything malformed past the format line fails below: no encoder from the spec, a weight list of the wrong length or shape
  if (!b || b.format !== 'world-engine-bundle/1') return null;
  const m = worldFromJSON(b.world); if (!m) return null;
  const enc = buildEncoder(b.spec, 1), pred = makeMLP(mulberry32(1), b.predictor.dims, false);
  const load = (ps, ws) => { if (ps.length !== ws.length) return false; for (let i = 0; i < ps.length; i++) { const w = b64ToF32(ws[i]); if (w.length !== ps[i].w.length) return false; ps[i].w.set(w); } return true; };
  if (!enc || !load(encParams(enc), b.encoder) || !load(mlpParams(pred), b.predictor.weights)) return null;
  return { world: m, model: { modality: b.modality === 'text' ? 'text' : 'image', enc, pred, k: b.k, vocab: b.vocab || null, std: !!b.std }, planner: b.planner };
}
function pixelToJSON(model) { return { D: model.D, dims: [model.pred.layers[0].nIn, ...model.pred.layers.map((L) => L.nOut)], weights: mlpParams(model.pred).map((p) => f32(p.w)) }; }
function pixelFromJSON(j) {
  if (!Array.isArray(j.dims)) return null;
  const pred = makeMLP(mulberry32(1), j.dims, false), ps = mlpParams(pred);
  if (ps.length !== j.weights.length) return null;
  for (let i = 0; i < ps.length; i++) { const w = b64ToF32(j.weights[i]); if (w.length !== ps[i].w.length) return null; ps[i].w.set(w); }
  return { modality: 'pixel', D: j.D, pred };
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const mlpParamsSafe = safe(mlpParams);
const standardizeSafe = safe(standardize);
const clausifySafe = safe(clausify);
const makeClauseEncoderSafe = safe(makeClauseEncoder);
const patchifySafe = safe(patchify);
const makePatchEncoderSafe = safe(makePatchEncoder);
const makeTwinEncoderSafe = safe(makeTwinEncoder);
const sideBySideSafe = safe(sideBySide);
const encFwdSafe = safe(encFwd);
const encBwdSafe = safe(encBwd);
const encParamsSafe = safe(encParams);
const buildEncoderSafe = safe(buildEncoder);
const prepSafe = safe(prep);
const newWorldModelSafe = safe(newWorldModel);
const newPixelModelSafe = safe(newPixelModel);
const withActionsSafe = safe(withActions);
const predictSafe = safe(predict);
const predictBackwardSafe = safe(predictBackward);
const transitionBatchSafe = safe(transitionBatch);
const latentStepSafe = safe(latentStep);
const factorStepSafe = safe(factorStep);
const factorDimsSafe = safe(factorDims);
const slownessSafe = safe(slowness);
const pixelStepSafe = safe(pixelStep);
const trainSafe = safe(train);
const encodeSafe = safe(encode);
const observeSafe = safe(observe);
const heldOutSafe = safe(heldOut);
const predictionErrorSafe = safe(predictionError);
const pixelErrorSafe = safe(pixelError);
const bytesToB64Safe = safe(bytesToB64);
const toBundleSafe = safe(toBundle);
const fromBundleSafe = safe(fromBundle);
const pixelToJSONSafe = safe(pixelToJSON);
const pixelFromJSONSafe = safe(pixelFromJSON);
export { standardizeSafe as standardize, clausifySafe as clausify, makeClauseEncoderSafe as makeClauseEncoder, patchifySafe as patchify, makePatchEncoderSafe as makePatchEncoder, makeTwinEncoderSafe as makeTwinEncoder, sideBySideSafe as sideBySide, encFwdSafe as encFwd, encBwdSafe as encBwd, encParamsSafe as encParams, buildEncoderSafe as buildEncoder, prepSafe as prep, mlpParamsSafe as mlpParams, newWorldModelSafe as newWorldModel, newPixelModelSafe as newPixelModel, withActionsSafe as withActions, predictSafe as predict, predictBackwardSafe as predictBackward, transitionBatchSafe as transitionBatch, latentStepSafe as latentStep, factorStepSafe as factorStep, factorDimsSafe as factorDims, slownessSafe as slowness, pixelStepSafe as pixelStep, trainSafe as train, encodeSafe as encode, observeSafe as observe, heldOutSafe as heldOut, predictionErrorSafe as predictionError, pixelErrorSafe as pixelError, bytesToB64Safe as bytesToB64, toBundleSafe as toBundle, fromBundleSafe as fromBundle, pixelToJSONSafe as pixelToJSON, pixelFromJSONSafe as pixelFromJSON };
