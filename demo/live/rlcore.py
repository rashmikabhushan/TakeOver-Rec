"""Shared code for notebooks 03 and 04 (methodology): data and MDP, the shared
history encoder and scorer, the losses of every learner, the training loop with
early stopping, and the evaluation protocol of notebook 02 (plus AUCs)."""
import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

SPLITS = ["train", "val", "gap", "test"]
TRAIN, VAL, GAP, TEST = range(4)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
PEN_DEFS = ("broad", "after_skip", "strict")


def tick(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---- robustness on Kaggle: out-of-memory handling, checkpoints, session deadline ----
EVAL_BS = 256          # evaluation batch; halved automatically after a GPU out-of-memory error (and kept smaller)
CKPT_MIN = 30          # minutes between mid-epoch checkpoints of a running configuration
DEADLINE = None        # wall-clock time (time.time()) at which a running configuration saves and stops


class SessionEnd(SystemExit):
    pass


def is_oom(e):
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def free_gpu():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def _save_atomic(obj, f):
    tmp = Path(str(f) + ".tmp"); torch.save(obj, tmp); tmp.replace(f)


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)


# =====================================================================
# Data and MDP
# =====================================================================
def load_data(proc, smoke=False, delta=1.0, share_w=0.1):
    """Loads notebook 01's tables and builds every per-row array the MDP needs."""
    cols = ["uid", "ts", "item_id", "is_organic", "played_ratio_pct", "liked", "disliked",
            "session_id", "run_id", "run_end", "split"]
    tab = pq.read_table(Path(proc) / "listens.parquet", columns=cols)
    col = lambda c: tab.column(c).to_numpy()
    D = dict(uid=col("uid").astype(np.int64), ts=col("ts").astype(np.int64), item=col("item_id").astype(np.int64),
             org=col("is_organic").astype(np.int8), ratio=col("played_ratio_pct").astype(np.int16),
             liked=col("liked").astype(bool), disliked=col("disliked").astype(bool),
             run_id=col("run_id").astype(np.int64), run_end=col("run_end").astype(bool),
             sess=col("session_id").astype(np.int64))
    D["split"] = np.concatenate([np.array([SPLITS.index(v) for v in ch.dictionary.to_pylist()], np.int8)[ch.indices.to_numpy()]
                                 for ch in tab.column("split").chunks])
    del tab; gc.collect()
    runs = pd.read_parquet(Path(proc) / "runs.parquet", columns=["end_idx", "chosen_idx", "takeover_broad",
                                                                "takeover_after_skip", "takeover_strict", "cut_by_split"])
    pairs = pd.read_parquet(Path(proc) / "pairs.parquet", columns=["state_idx", "chosen_item", "strict"])
    if smoke:                                     # first 300 users (code check), or the first `smoke` users if a number is given
        n_users = 300 if smoke is True else int(smoke)
        n_keep = int(np.searchsorted(D["uid"], np.unique(D["uid"])[n_users]))
        D = {k: v[:n_keep] for k, v in D.items()}
        runs = runs[runs.end_idx < n_keep]; pairs = pairs[pairs.state_idx < n_keep]
    n = len(D["uid"])
    first = np.r_[True, D["uid"][1:] != D["uid"][:-1]]
    D["urow"] = np.cumsum(first) - 1
    D["row_start"] = np.flatnonzero(first)[D["urow"]]
    # catalogue = tracks seen in training
    D["train_items"] = np.unique(D["item"][D["split"] == TRAIN]); D["N"] = N = len(D["train_items"])
    D["iidx"] = to_idx(D, D["item"])
    # event tokens (0 = padding)
    D["share_tok"] = (np.minimum(D["ratio"], 100) // 10 + 1).astype(np.int8)          # 1..11
    D["fb_tok"] = (1 + D["liked"] + 2 * D["disliked"]).astype(np.int8)                 # 1 none, 2 like, 3 dislike, 4 both
    D["org_tok"] = (D["org"] + 1).astype(np.int8)                                       # 1 recommended, 2 self-chosen
    # MDP: actions are recommended listens inside a run; one run = one episode
    D["rec"] = (D["org"] == 0) & (D["run_id"] >= 0)
    D["reward"] = (D["liked"] + share_w * np.minimum(D["ratio"], 100) / 100 - delta * D["disliked"]).astype(np.float32)
    D["done"] = D["run_end"]
    ok = ~runs.cut_by_split.to_numpy()
    for name, c in zip(PEN_DEFS, ("takeover_broad", "takeover_after_skip", "takeover_strict")):
        p = np.zeros(n, bool); p[runs.end_idx.to_numpy()[runs[c].to_numpy() & ok]] = True
        D[f"pen_{name}"] = p
    D["end_ok"] = np.zeros(n, bool); D["end_ok"][runs.end_idx.to_numpy()[ok]] = True       # run end not cut by a split
    # idea B: chosen song stored at the row of the skipped song (the pair's state)
    D["pair_c"] = np.zeros(n, np.int64); D["pair_c"][pairs.state_idx.to_numpy()] = to_idx(D, pairs.chosen_item.to_numpy())
    D["pair_strict"] = np.zeros(n, bool); D["pair_strict"][pairs.state_idx.to_numpy()] = pairs.strict.to_numpy()
    D["pair_state"] = np.zeros(n, bool); D["pair_state"][pairs.state_idx.to_numpy()] = True
    # takeover-ending runs: their chosen listen (for the takeover slice)
    D["tk_chosen_rows"] = runs.chosen_idx.to_numpy()[runs.takeover_broad.to_numpy() & ok]
    # sampling distribution of negatives: train popularity ** 0.75
    cnt = np.bincount(D["iidx"][D["split"] == TRAIN], minlength=N + 1).astype(np.float64)
    q = (cnt + 1) ** 0.75; q[0] = 0; D["q"] = q / q.sum(); D["pop"] = cnt
    D["succ_idx"], D["succ_val"] = build_successors(D)
    return D


def build_successors(D, window=3, top=50):
    """Sequential-rules table (notebook 02, part 9): for every song its most frequent successors
    within `window` steps in the same training session, weight 1/gap; stored as log(1 + weight)."""
    import scipy.sparse as sp
    N, it, ok = D["N"], D["iidx"], (D["split"] == TRAIN) & (D["iidx"] > 0)
    S = None
    for gap in range(1, window + 1):
        a = np.flatnonzero(ok[:-gap] & ok[gap:] & (D["sess"][:-gap] == D["sess"][gap:]))
        C = sp.csr_matrix((np.full(len(a), 1.0 / gap, np.float32), (it[a], it[a + gap])), shape=(N + 1, N + 1))
        S = C if S is None else S + C
    S = S.tocsr(); S.sum_duplicates()
    rows = np.repeat(np.arange(N + 1), np.diff(S.indptr))
    o = np.lexsort((-S.data, rows)); rk = np.arange(len(o)) - S.indptr[rows[o]]
    keep = rk < top; k = o[keep]
    idx = np.zeros((N + 1, top), np.int32); val = np.zeros((N + 1, top), np.float32)
    idx[rows[k], rk[keep]] = S.indices[k]; val[rows[k], rk[keep]] = np.log1p(S.data[k])
    return idx, val


def to_idx(D, raw):
    raw = np.asarray(raw, np.int64); ti, N = D["train_items"], len(D["train_items"])
    k = np.minimum(np.searchsorted(ti, raw), N - 1)
    return np.where(ti[k] == raw, k + 1, 0).astype(np.int64)


def returns(D, gamma):
    """Discounted return inside each run: G_t = r_t + gamma * G_{t+1} (0 after the run end)."""
    G = np.zeros(len(D["reward"]), np.float32)
    rows = np.flatnonzero(D["rec"])
    end = np.zeros(len(D["reward"]), np.int64); last = rows[D["done"][rows]]
    rid = D["run_id"][rows]; order_end = np.full(rid.max() + 1, -1, np.int64); order_end[D["run_id"][last]] = last
    dist = order_end[rid] - rows
    o = np.argsort(dist, kind="stable"); ds = dist[o]
    b = np.searchsorted(ds, np.arange(ds.max() + 2))
    for lev in range(ds.max() + 1):
        idx = rows[o[b[lev]:b[lev + 1]]]
        G[idx] = D["reward"][idx] + (gamma * G[idx + 1] if lev > 0 else 0)
    return G


def to_tensors(D, gamma_ret=0.9):
    keys = ["iidx", "org_tok", "share_tok", "fb_tok", "rec", "reward", "done", "pair_c", "sess", "liked", "disliked"] + [f"pen_{p}" for p in PEN_DEFS]
    T = {k: torch.from_numpy(np.ascontiguousarray(D[k])).to(DEVICE) for k in keys}
    T["G"] = torch.from_numpy(returns(D, gamma_ret)).to(DEVICE)
    T["ts"] = torch.from_numpy(D["ts"]).to(DEVICE); T["row_start"] = torch.from_numpy(D["row_start"]).to(DEVICE)
    T["ratio_f"] = torch.from_numpy((np.minimum(D["ratio"], 100) / 100).astype(np.float32)).to(DEVICE)
    T["q"] = torch.from_numpy(D["q"]).float().to(DEVICE)
    T["logq"] = torch.log(T["q"].clamp(min=1e-30))
    tk = np.zeros(len(D["iidx"]), bool); tk[D["tk_chosen_rows"]] = True
    T["tk_chosen"] = torch.from_numpy(tk).to(DEVICE)        # the listener's own pick right after a takeover
    T["succ_idx"] = torch.from_numpy(D["succ_idx"]).long().to(DEVICE); T["succ_val"] = torch.from_numpy(D["succ_val"]).to(DEVICE)
    return T


def train_windows(D, n):
    """Row numbers of non-overlapping windows of n+1 training events per user (-1 = padding)."""
    tr = np.flatnonzero(D["split"] == TRAIN); u = D["urow"][tr]
    b = np.flatnonzero(np.diff(u)) + 1; lo, hi = np.r_[0, b], np.r_[b, len(tr)]
    parts = [np.arange(h, l + 1, -n) for l, h in zip(lo, hi)]
    ends = np.concatenate(parts); lo_of = np.repeat(lo, [len(p) for p in parts])
    r = ends[:, None] - (n + 1) + np.arange(n + 1)[None, :]
    return np.where(r >= lo_of[:, None], tr[np.maximum(r, 0)], -1).astype(np.int64)


def windows_before(D, P, n):
    """Row numbers of the n events before each evaluation point P (-1 = padding)."""
    r = P[:, None] - n + np.arange(n)[None, :]
    return np.where(r >= D["row_start"][P][:, None], r, -1)


# =====================================================================
# Shared history encoder and scorer
# score(s, a) = proj(h(s)) . e(a) + b(a) + w . f(s, a)
# with four behavioural features f, computed over a long context (the FEAT_CTX events before the
# encoder window plus the window itself):
#   f1 = log(1 + number of plays of a in the context)
#   f2 = event-decayed plays:  sum over plays of exp(-(events ago) / 20)
#   f3 = time-decayed plays:   sum over plays of exp(-(seconds ago) / 1 day)   (the personal-history baseline)
#   f4 = transition score from the last song to a (sequential-rules table of notebook 02)
# =====================================================================
N_FEAT, RECENCY_T, DECAY_H = 4, 20.0, 86400.0
FEAT_CTX = 800                     # extra events before the encoder window used only for the features


class Agent(nn.Module):
    def __init__(self, N, d, layers, heads, max_len, dropout, out_heads=("pi",), value=False, gate=False):
        super().__init__()
        self.N, self.heads, self.max_len = N, heads, max_len
        self.item = nn.Embedding(N + 1, d, padding_idx=0)
        self.org = nn.Embedding(3, d, padding_idx=0)
        self.share = nn.Embedding(12, d, padding_idx=0)
        self.fb = nn.Embedding(5, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        for e in (self.item, self.org, self.share, self.fb, self.pos):
            nn.init.normal_(e.weight, std=d ** -0.5)
            if e.padding_idx is not None:
                with torch.no_grad(): e.weight[0].zero_()
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.ModuleDict({h: nn.Linear(d, d) for h in out_heads})
        for p in self.proj.values():
            nn.init.eye_(p.weight); nn.init.zeros_(p.bias)
        self.bias = nn.ParameterDict({h: nn.Parameter(torch.zeros(N + 1)) for h in out_heads})
        self.fw = nn.ParameterDict({h: nn.Parameter(torch.ones(N_FEAT)) for h in out_heads})   # feature weights, start at 1
        # optional state-conditioned gate: w(s) = fw * softplus(G h(s)) / ln 2, equal to fw at initialisation.
        # It lets the scorer lean on repeats in some states (the user returning to known songs) and on
        # transitions in others (following the recommender's flow), instead of one fixed mix for all states.
        # gate="full" also scales the embedding term (dot product + item bias), so that in some states the scorer
        # can rely on the behavioural features alone (e.g. right after the listener takes over).
        self.gate = None; self.gate_emb = gate == "full"
        if gate:
            self.gate = nn.ModuleDict({h: nn.Linear(d, N_FEAT + int(self.gate_emb)) for h in out_heads})
            for g in self.gate.values():
                nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        self.value = nn.Linear(d, 1) if value else None
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)
        self.register_buffer("eye", torch.eye(max_len, dtype=torch.bool), persistent=False)

    def encode(self, it, og, sh, fb):
        n = it.size(1)
        h = self.drop(self.item(it) + self.org(og) + self.share(sh) + self.fb(fb) + self.pos.weight[:n])
        blocked = (self.causal[:n, :n][None] | (it == 0)[:, None, :]) & ~self.eye[:n, :n][None]
        return self.norm(self.enc(h, mask=blocked.repeat_interleave(self.heads, 0)))

    def score(self, H, head, items, Fx, detach=False):
        """items: same shape as H[..., 0] (one item per position) or 1-D (shared candidate set);
        Fx: behavioural features of the same items (last dimension = N_FEAT)."""
        # detach=True: the head learns on a frozen state and frozen item vectors (used for the behaviour head)
        W = self.item.weight.detach() if detach else self.item.weight
        z = self.proj[head](H.detach() if detach else H).float()
        if items.dim() == 1:
            s = z @ W[items].float().T
        else:
            s = (z * W[items].float()).sum(-1)
        Hg = H.detach() if detach else H
        w = self.feat_w(Hg, head); s = s + self.bias[head][items]
        ge = self.emb_w(Hg, head)
        if items.dim() == 1:
            if w.dim() > 1: w = w.unsqueeze(-2)       # broadcast over the shared candidate set
            if ge is not None: ge = ge.unsqueeze(-1)
        if ge is not None: s = s * ge
        return s + (Fx * w).sum(-1)

    def feat_w(self, H, head):
        """Feature weights: one global vector, or one per state when the gate is on."""
        if self.gate is None:
            return self.fw[head]
        return self.fw[head] * F.softplus(self.gate[head](H.float())[..., :N_FEAT]) / math.log(2.0)

    def emb_w(self, H, head):
        """Per-state multiplier of the embedding term (gate="full" only), 1 at initialisation."""
        if not self.gate_emb:
            return None
        return F.softplus(self.gate[head](H.float())[..., N_FEAT]) / math.log(2.0)

    def score_all(self, h, head, xf, tf, tnow, T):
        """Full-catalogue scores (items 1..N) in the state after the last event of the context xf (B x Lf)."""
        s = self.proj[head](h).float() @ self.item.weight[1:].float().T + self.bias[head][1:]
        ge = self.emb_w(h, head)
        if ge is not None: s = s * ge[:, None]
        return s + feats_all_weighted(xf, tf, tnow, T, s, self.feat_w(h, head))


def feats_all_weighted(xf, tf, tnow, T, s_like, w):
    """Adds w . f(s, a) for every catalogue item a to a zero tensor shaped like s_like (B x N)."""
    B, Lf = xf.shape
    if w.dim() == 2:                                   # per-row weights (gate): B x 4 -> list of B x 1 columns
        w = [w[:, k:k + 1] for k in range(w.size(1))]
    col = (xf - 1).clamp(min=0); real = (xf > 0).float()
    t = torch.arange(Lf, device=xf.device).float()
    out = torch.zeros_like(s_like)
    out = out + w[0] * torch.log1p(torch.zeros_like(s_like).scatter_add_(1, col, real))
    out = out + w[1] * torch.zeros_like(s_like).scatter_add_(1, col, real * torch.exp(-((Lf - 1) - t) / RECENCY_T)[None])
    dt = (tnow[:, None] - tf).clamp(min=0).float()
    out = out + w[2] * torch.zeros_like(s_like).scatter_add_(1, col, real * torch.exp(-dt / DECAY_H))
    last = xf[:, -1]
    sc, sv = T["succ_idx"][last], T["succ_val"][last] * (last > 0).float()[:, None]
    out = out + w[3] * torch.zeros_like(s_like).scatter_add_(1, (sc - 1).clamp(min=0), sv * (sc > 0).float())
    return out


def _ctx_masks(C, n, Lf, device):
    jj = torch.arange(n, device=device); tt = torch.arange(Lf, device=device)
    M = (tt[None, :] <= (C + jj)[:, None])                                                   # n x Lf
    Aevt = torch.exp(-((C + jj)[:, None] - tt[None, :]).clamp(min=0).float() / RECENCY_T) * M
    return jj, M, Aevt


def feats_pos(xf, tf, y, tnow, T, C):
    """Features of y[b, j] in the state at window position j (= context index C + j)  -> B x n x 4.
    xf, tf: context items and times (B x Lf, Lf = C + n); tnow: decision time of each position (B x n)."""
    B, Lf = xf.shape; n = y.size(1)
    jj, M, Aevt = _ctx_masks(C, n, Lf, xf.device)
    eq = ((xf[:, None, :] == y[:, :, None]) & M[None] & (y[:, :, None] > 0) & (xf[:, None, :] > 0)).float()
    cnt = eq.sum(-1)
    evt = (eq * Aevt[None]).sum(-1)
    dt = (tnow[:, :, None] - tf[:, None, :]).clamp(min=0).float()
    tim = (eq * torch.exp(-dt / DECAY_H)).sum(-1)
    last = xf[:, C + jj]
    tr = ((T["succ_idx"][last] == y[..., None]).float() * T["succ_val"][last]).sum(-1) * (y > 0).float()
    return torch.stack([torch.log1p(cnt), evt, tim, tr], -1)


def feats_set(xf, tf, cand, tnow, T, N, C):
    """Features of each shared candidate cand[k] in the state at every window position  -> B x n x K x 4."""
    B, Lf = xf.shape; n = tnow.size(1); K = len(cand)
    jj, M, Aevt = _ctx_masks(C, n, Lf, xf.device)
    lut = torch.full((N + 1,), -1, dtype=torch.long, device=xf.device)
    lut[cand] = torch.arange(K, device=xf.device)
    m = lut[xf]
    oh = torch.zeros(B, Lf, K, device=xf.device)
    oh.scatter_(2, m.clamp(min=0).unsqueeze(-1), (m >= 0).unsqueeze(-1).float())
    cnt = torch.matmul(M.float(), oh)                                                        # B x n x K
    evt = torch.matmul(Aevt, oh)
    dt = (tnow[:, :, None] - tf[:, None, :]).clamp(min=0).float()
    tim = torch.bmm(torch.exp(-dt / DECAY_H) * M[None], oh)
    last = xf[:, C + jj]
    ms = lut[T["succ_idx"][last]]
    tr = torch.zeros(B, n, K, device=xf.device).scatter_add_(2, ms.clamp(min=0), T["succ_val"][last] * (ms >= 0).float())
    return torch.stack([torch.log1p(cnt), evt, tim, tr], -1)


def feats_last(xf, tf, cand, tnow, T):
    """Features of per-row candidates cand (B x C') in the state after the last context event  -> B x C' x 4."""
    B, Lf = xf.shape
    t = torch.arange(Lf, device=xf.device).float()
    eq = ((xf[:, None, :] == cand[:, :, None]) & (cand[:, :, None] > 0) & (xf[:, None, :] > 0)).float()
    cnt = eq.sum(-1)
    evt = (eq * torch.exp(-((Lf - 1) - t) / RECENCY_T)[None, None]).sum(-1)
    tim = (eq * torch.exp(-(tnow[:, None] - tf).clamp(min=0).float() / DECAY_H)[:, None, :]).sum(-1)
    li = xf[:, -1]
    tr = ((T["succ_idx"][li][:, None, :] == cand[:, :, None]).float() * T["succ_val"][li][:, None, :]).sum(-1) * (cand > 0).float()
    return torch.stack([torch.log1p(cnt), evt, tim, tr], -1)


def window_tensors(D, T, P, n):
    """For each evaluation point P: encoder tokens of the n events before it, and the long feature context
    (items, times) of the FEAT_CTX + n events before it, plus the decision time."""
    R = torch.from_numpy(windows_before(D, P, FEAT_CTX + n)).to(DEVICE)
    ok = R >= 0; Rc = R.clamp(min=0)
    tok = lambda k: T[k][Rc[:, -n:]].long() * ok[:, -n:]
    xf = T["iidx"][Rc] * ok
    return dict(it=xf[:, -n:], og=tok("org_tok"), sh=tok("share_tok"), fb=tok("fb_tok"),
                xf=xf, tf=T["ts"][Rc], tnow=T["ts"][torch.from_numpy(P).to(DEVICE)])


def sampled_logp(s_pos, s_neg, logq_pos, logq_neg, y, neg):
    """log pi(a|s) under a sampled softmax with log-Q correction (Yi et al., 2019)."""
    ln = (s_neg - logq_neg).masked_fill(neg.view(1, 1, -1) == y.unsqueeze(-1), -1e9)
    lp = s_pos - logq_pos
    return lp - torch.logsumexp(torch.cat([lp.unsqueeze(-1), ln], -1), -1)


# =====================================================================
# Learners: one function computes the loss of every algorithm
# =====================================================================
HEADS = {"bc_rec": ("pi",), "bc_all": ("pi",), "reinforce": ("pi", "beta"), "cql": ("q",), "iql": ("q", "pi")}
RANK_HEAD = {"bc_rec": "pi", "bc_all": "pi", "reinforce": "pi", "cql": "q", "iql": "pi"}


def batch_context(T, R, C):
    """From training windows R (B x n+1 rows, last column = real row) build the long feature context:
    the C events before the window plus the window (same user only). Returns the window rows, the context
    items and times (B x C+n) and the decision time of every window position (B x n)."""
    n = R.size(1) - 1; Lr = R[:, -1]
    Rf = Lr[:, None] - (C + n) + torch.arange(C + n + 1, device=R.device)[None, :]
    okf = Rf >= T["row_start"][Lr][:, None]
    Rf = torch.where(okf, Rf, torch.full_like(Rf, -1))
    xf = T["iidx"][Rf.clamp(min=0)] * okf; tsf = T["ts"][Rf.clamp(min=0)]
    return Rf[:, C:], xf[:, :-1], tsf[:, :-1], tsf[:, C + 1:]


def masked_mean(v, m):
    return (v * m).sum() / m.sum().clamp(min=1)


def loss_fn(model, target, T, R, cfg, N):
    a = cfg["algo"]; K = cfg["n_neg"]; C = FEAT_CTX
    R, xf, tf, tnow = batch_context(T, R, C)
    ok = R >= 0; Rc = R.clamp(min=0)
    it = T["iidx"][Rc] * ok
    tok = lambda k: T[k][Rc].long() * ok
    xin = (it[:, :-1], tok("org_tok")[:, :-1], tok("share_tok")[:, :-1], tok("fb_tok")[:, :-1])
    y = it[:, 1:]                                         # action taken at position j (event j+1)
    yr = Rc[:, 1:]
    valid = ok[:, 1:] & ok[:, :-1] & (y > 0)
    act = valid if a == "bc_all" else valid & T["rec"][yr]
    with torch.autocast("cuda", enabled=DEVICE == "cuda"):
        H = model.encode(*xin)
    H = H.float()
    neg = torch.unique(torch.multinomial(T["q"], K, replacement=True))
    logq_neg = torch.log(K * T["q"][neg]); logq_pos = torch.log(K * T["q"][y].clamp(min=1e-30))
    c_pos = feats_pos(xf, tf, y, tnow, T, C); c_neg = feats_set(xf, tf, neg, tnow, T, N, C)
    # leave-one-out: the transition table was counted on these training pairs, so remove the pair's own count
    same = ((T["sess"][Rc[:, :-1]] == T["sess"][yr]) & valid).float()
    c_pos = torch.cat([c_pos[..., :3], torch.log1p((torch.expm1(c_pos[..., 3:]) - same[..., None]).clamp(min=0))], -1)
    r = T["reward"][yr]
    if cfg.get("lam", 0) > 0:
        r = r - cfg["lam"] * T[f"pen_{cfg['pen']}"][yr].float()
    done = T["done"][yr]
    has_next = torch.zeros_like(valid); has_next[:, :-1] = valid[:, 1:]
    td_mask = act & (done | has_next)
    logs = {}

    def logp(head, detach=False):
        sp = model.score(H, head, y, c_pos, detach); sn = model.score(H, head, neg, c_neg, detach)
        return sampled_logp(sp, sn, logq_pos, logq_neg, y, neg), sp

    if a in ("bc_rec", "bc_all"):
        lp, sp = logp("pi"); loss = masked_mean(-lp, act)
    elif a == "reinforce":
        lp, sp = logp("pi"); lb, _ = logp("beta", detach=True)
        with torch.no_grad():
            ratio = torch.exp(lp - lb).clamp(max=cfg["cap"])
            p = torch.exp(lp).clamp(max=1.0)
            lam_k = cfg["K"] * (1 - p) ** (cfg["K"] - 1)
            adv = T["G"][yr].clamp(min=0)   # return of the step, not centred (Chen et al.); clipped at 0 because a negative
                                            # weight on log pi has no lower bound and drives the policy apart
            wt = ratio * lam_k * adv
            wt = wt / masked_mean(wt, act).clamp(min=1e-6)       # self-normalised weights (mean 1): stops the weights from running away
        loss = masked_mean(-wt * lp, act) + masked_mean(-lb, act)
        logs["is_weight"] = float(masked_mean(ratio, act))
    elif a == "cql":
        sp = model.score(H, "q", y, c_pos); sn = model.score(H, "q", neg, c_neg)
        with torch.no_grad():
            with torch.autocast("cuda", enabled=DEVICE == "cuda"):
                Ht = target.encode(*xin)
            Ht = Ht.float()
            best = torch.maximum(target.score(Ht, "q", y, c_pos), target.score(Ht, "q", neg, c_neg).max(-1).values)
            nxt = torch.zeros_like(best); nxt[:, :-1] = best[:, 1:]
            ytd = r + cfg["gamma"] * (~done).float() * nxt
        td = masked_mean((sp - ytd) ** 2, td_mask)
        cql = masked_mean(-sampled_logp(sp, sn, torch.zeros_like(sp), logq_neg, y, neg), act)
        loss = td + cfg["alpha"] * cql
        logs.update(td=float(td.detach()), cql=float(cql.detach()))
    elif a == "iql":
        sq = model.score(H, "q", y, c_pos)
        V = model.value(H).squeeze(-1).float()
        with torch.no_grad():
            with torch.autocast("cuda", enabled=DEVICE == "cuda"):
                Ht = target.encode(*xin)
            Ht = Ht.float()
            tq = target.score(Ht, "q", y, c_pos)
            vn = torch.zeros_like(V); vn[:, :-1] = V.detach()[:, 1:]
            ytd = r + cfg["gamma"] * (~done).float() * vn
        q_loss = masked_mean((sq - ytd) ** 2, td_mask)
        u = tq - V
        v_loss = masked_mean(torch.abs(cfg["tau"] - (u < 0).float()) * u ** 2, act)
        lp, sp = logp("pi")
        w = torch.exp(cfg["beta"] * (tq - V.detach())).clamp(max=100.0)
        pi_loss = masked_mean(-w * lp, act)
        loss = q_loss + v_loss + pi_loss
        logs.update(q=float(q_loss.detach()), v=float(v_loss.detach()), pi=float(pi_loss.detach()))
    # self-chosen listens as demonstrations: when the listener picks a song themself (organic listen), that pick
    # shows what they wanted in this state. The ranking head imitates these picks with weight org_w. Without it the
    # learners only ever see recommended actions, yet the takeover slice is made of exactly these own choices.
    if cfg.get("org_w", 0) > 0:
        om = valid & (~T["rec"][yr] | T["tk_chosen"][yr])
        if om.any():
            lpo, _ = logp(RANK_HEAD[a])
            # picks made right after a takeover (the recommender lost the listener) get weight tk_w
            wo = 1.0 + (cfg.get("tk_w", 1.0) - 1.0) * T["tk_chosen"][yr].float()
            lo = masked_mean(-wo * lpo, om)
            loss = loss + cfg["org_w"] * lo
            logs["org"] = float(lo.detach())
    # idea B: the chosen song should score above the skipped song in the same state
    if cfg.get("eta", 0) > 0:
        c = T["pair_c"][yr] * act; pm = c > 0
        if pm.any():
            cc = feats_pos(xf, tf, c, tnow, T, C)
            lb_ = 0.0
            for h in (("q", "pi") if a == "iql" else (RANK_HEAD[a],)):
                ss = model.score(H, h, y, c_pos); sc = model.score(H, h, c, cc)
                lb_ = lb_ + masked_mean(F.softplus(ss - sc), pm)
            loss = loss + cfg["eta"] * lb_
            logs["pair"] = float(lb_.detach())
    return loss, logs


# =====================================================================
# Evaluation (same protocol as notebook 02, plus AUCs and popularity)
# =====================================================================
def eval_set(D, code):
    pos = np.flatnonzero(D["split"] == code)
    has_pair = D["pair_state"][pos]                         # idea-B pair: state = history before the skipped song
    ext = np.where(has_pair, D["pair_c"][pos], -1)          # chosen song (0 = not in catalogue, -1 = no pair)
    return dict(name=SPLITS[code], pos=pos, tgt=D["iidx"][pos], ext=ext, user=D["urow"][pos],
                slices={"all": np.ones(len(pos), bool),
                        "listen+": D["ratio"][pos] >= 50,
                        "recommended": D["org"][pos] == 0,
                        "positive": D["rec"][pos] & (D["liked"][pos] | (D["ratio"][pos] >= 100)),   # reward >= 0.1
                        "takeover": np.isin(pos, D["tk_chosen_rows"])},
                pair=has_pair, strict=has_pair & D["pair_strict"][pos],
                skip=D["ratio"][pos] < 50, rec=D["rec"][pos],
                end=D["done"][pos] & D["end_ok"][pos], tk_end=D["pen_broad"][pos])


KS_ALL = (5, 10, 20, 100)   # k values used by Yambda (10, 100), SQN / SA2C (5, 10, 20) and Matveev et al. (100)
def per_point(rank):
    r = np.asarray(rank, float)
    disc = np.where(np.isfinite(r), 1 / np.log2(r + 1), 0.0)
    out = {}
    for k in KS_ALL:                       # one target per point, so Recall@k = HR@k
        out[f"NDCG@{k}"] = np.where(r <= k, disc, 0.0)
        out[f"Recall@{k}"] = (r <= k).astype(float)
    out["MRR"] = np.where(np.isfinite(r), 1 / r, 0.0)
    return out


def auc(pos_scores, neg_scores):
    """P(score of a positive > score of a negative), ties = 0.5 (Mann-Whitney)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0: return float("nan")
    s = np.r_[pos_scores, neg_scores]
    rk = pd.Series(s).rank(method="average").to_numpy()
    n1 = len(pos_scores)
    return float((rk[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg_scores)))


def summarise(out, E, D=None):
    rank, cmp, st = out["rank"], out["cmp"], out["s_tgt"]
    v = per_point(rank); res = {}
    for s, m in E["slices"].items():
        for k, a in v.items():
            res[f"{s}|{k}"] = float(a[m].mean()) if m.any() else float("nan")
    res["pairs|acc"] = float(np.nanmean(cmp[E["pair"]])) if E["pair"].any() else float("nan")
    res["pairs-strict|acc"] = float(np.nanmean(cmp[E["strict"]])) if E["strict"].any() else float("nan")
    ok = np.isfinite(st)
    m = E["rec"] & ok
    res["auc_skip"] = auc(st[m & ~E["skip"]], st[m & E["skip"]])           # played songs above skipped songs
    m = E["end"] & ok
    res["auc_takeover"] = auc(st[m & ~E["tk_end"]], st[m & E["tk_end"]])   # last song of quit runs above takeover runs
    if out.get("top") is not None and D is not None:
        top = out["top"]
        res["coverage@10"] = len(np.unique(top)) / D["N"]
        pr = np.argsort(np.argsort(-D["pop"][1:], kind="stable")) / D["N"]       # 0 = most popular
        res["pop_percentile@10"] = float(pr[top - 1].mean())
    return res


def boot_ci(values, users, B=1000, seed=0):
    u, inv = np.unique(users, return_inverse=True)
    s, c = np.bincount(inv, values), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    est = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def evaluate(model, head, D, T, E, topk=0, bs=None, sel=None):
    """Full-catalogue evaluation; on a GPU out-of-memory error the batch is halved and the pass repeated."""
    global EVAL_BS
    while True:
        try:
            return _evaluate(model, head, D, T, E, topk, bs or EVAL_BS, sel)
        except RuntimeError as e:
            if not is_oom(e): raise
            b = (bs or EVAL_BS) // 2; bs = None
            free_gpu()
            if b < 1: raise
            EVAL_BS = b
            tick(f"GPU out of memory in evaluation: retrying with batch {b}")


@torch.no_grad()
def _evaluate(model, head, D, T, E, topk, bs, sel):
    model.eval(); n = model.max_len
    idx = np.arange(len(E["pos"])) if sel is None else np.flatnonzero(sel)
    L = len(E["pos"])
    rank = np.full(L, np.nan); cmp = np.full(L, np.nan); st_all = np.full(L, np.nan)
    top = np.zeros((L, topk), np.int64) if topk else None
    for b0 in range(0, len(idx), bs):
        j = idx[b0:b0 + bs]
        W = window_tensors(D, T, E["pos"][j], n)
        with torch.autocast("cuda", enabled=DEVICE == "cuda"):
            H = model.encode(W["it"], W["og"], W["sh"], W["fb"])
        s = model.score_all(H[:, -1].float(), head, W["xf"], W["tf"], W["tnow"], T)
        t = torch.from_numpy(E["tgt"][j]).to(DEVICE) - 1; e = torch.from_numpy(E["ext"][j]).to(DEVICE) - 1
        st = s.gather(1, t.clamp(min=0)[:, None])
        r = (1 + (s > st).sum(1) + 0.5 * ((s == st).sum(1) - 1)).float()
        r = torch.where(t < 0, torch.full_like(r, float("inf")), r)
        se = s.gather(1, e.clamp(min=0)[:, None])[:, 0]; st = st[:, 0]
        c = torch.where(se > st, 1.0, torch.where(se < st, 0.0, 0.5))
        c = torch.where(e == -1, torch.where(t < 0, 0.5, 0.0), c)
        c = torch.where((t < 0) & (e >= 0), torch.ones_like(c), c)
        c = torch.where(e < -1, torch.full_like(c, float("nan")), c)
        rank[j], cmp[j] = r.cpu().numpy(), c.cpu().numpy()
        st_all[j] = torch.where(t < 0, torch.full_like(st, float("nan")), st).cpu().numpy()
        if topk: top[j] = (s.topk(topk, dim=1).indices + 1).cpu().numpy()
        del s, H, W
    model.train()
    return dict(rank=rank, cmp=cmp, s_tgt=st_all, top=top)


# =====================================================================
# Late fusion with the personal-history baseline (notebook 06)
# fused score = model score + w * log(1 + History score), History score = sum over the listener's earlier
# plays of the song of 0.5 ** (age / half-life)  (notebook 02, part 8; selected half-life 24 h).
# Plays older than HIST_DAYS days add less than 0.5 ** (24 * HIST_DAYS / half-life) and are left out.
# =====================================================================
HIST_HL_H, HIST_DAYS, HIST_CAP = 24.0, 30, 20000


def hist_scores(D, T, P, hl_h=None, days=None, cap=None):
    """log(1 + time-decayed play count) of every catalogue item for each evaluation point P  -> B x N (GPU)."""
    hl_h, days, cap = hl_h or HIST_HL_H, days or HIST_DAYS, cap or HIST_CAP
    if "_hkey" not in D:                                   # rows are sorted by user, then time
        D["_hkey"] = D["urow"].astype(np.int64) * (1 << 31) + D["ts"]
        assert np.all(np.diff(D["_hkey"]) >= 0), "rows are not sorted by user and time"
    P = np.asarray(P)
    lo = np.searchsorted(D["_hkey"], D["urow"][P].astype(np.int64) * (1 << 31) + D["ts"][P] - days * 86400, "left")
    lo = np.maximum(np.maximum(lo, D["row_start"][P]), P - cap)
    L = max(int((P - lo).max()), 1)
    r = P[:, None] - L + np.arange(L)[None, :]
    ok = torch.from_numpy(r >= lo[:, None]).to(DEVICE)
    R = torch.from_numpy(np.maximum(r, 0)).to(DEVICE)
    it = T["iidx"][R] * ok
    age = (T["ts"][torch.from_numpy(P).to(DEVICE)][:, None] - T["ts"][R]).clamp(min=0).float()
    w = torch.pow(0.5, age / (hl_h * 3600.0)) * (it > 0).float()
    H = torch.zeros(len(P), D["N"], device=DEVICE).scatter_add_(1, (it - 1).clamp(min=0), w)
    return torch.log1p(H)


def evaluate_fused(model, head, D, T, E, ws, topk=0, bs=None, sel=None):
    """Full-catalogue evaluation of base + w * history for every w in ws (one encoder pass).  Returns {w: out}.
    model: a trained agent, "sr" (the sequential-rules score of the last song, notebook 02's SR baseline) or
    None (history alone). Without a model, ties are broken by training popularity (as the notebook-02 fallback)."""
    global EVAL_BS
    while True:
        try:
            return _evaluate_fused(model, head, D, T, E, list(ws), topk, bs or EVAL_BS, sel)
        except RuntimeError as e:
            if not is_oom(e): raise
            b = (bs or EVAL_BS) // 2; bs = None
            free_gpu()
            if b < 1: raise
            EVAL_BS = b
            tick(f"GPU out of memory in fused evaluation: retrying with batch {b}")


@torch.no_grad()
def _evaluate_fused(model, head, D, T, E, ws, topk, bs, sel):
    agent = model is not None and not isinstance(model, str)
    if agent: model.eval()
    n = model.max_len if agent else 1
    tie = 1e-6 * torch.log1p(torch.from_numpy(D["pop"][1:]).float().to(DEVICE))[None]
    idx = np.arange(len(E["pos"])) if sel is None else np.flatnonzero(sel)
    L = len(E["pos"])
    res = {w: dict(rank=np.full(L, np.nan), cmp=np.full(L, np.nan), s_tgt=np.full(L, np.nan),
                   top=np.zeros((L, topk), np.int64) if topk else None) for w in ws}
    for b0 in range(0, len(idx), bs):
        j = idx[b0:b0 + bs]
        Hh = hist_scores(D, T, E["pos"][j])
        if agent:
            W = window_tensors(D, T, E["pos"][j], n)
            with torch.autocast("cuda", enabled=DEVICE == "cuda"):
                H = model.encode(W["it"], W["og"], W["sh"], W["fb"])
            s0 = model.score_all(H[:, -1].float(), head, W["xf"], W["tf"], W["tnow"], T); del H, W
        elif model == "sr":
            P = torch.from_numpy(E["pos"][j]).to(DEVICE)
            last = torch.where(P - 1 >= T["row_start"][P], T["iidx"][(P - 1).clamp(min=0)], torch.zeros_like(P))
            sc, sv = T["succ_idx"][last], T["succ_val"][last] * (last > 0).float()[:, None]
            s0 = torch.zeros_like(Hh).scatter_add_(1, (sc - 1).clamp(min=0), sv * (sc > 0).float()) + tie
        else:
            s0 = tie.expand_as(Hh).clone()
        t = torch.from_numpy(E["tgt"][j]).to(DEVICE) - 1; e = torch.from_numpy(E["ext"][j]).to(DEVICE) - 1
        for w in ws:
            s = s0 + w * Hh if w else s0
            st = s.gather(1, t.clamp(min=0)[:, None])
            r = (1 + (s > st).sum(1) + 0.5 * ((s == st).sum(1) - 1)).float()
            r = torch.where(t < 0, torch.full_like(r, float("inf")), r)
            se = s.gather(1, e.clamp(min=0)[:, None])[:, 0]; st = st[:, 0]
            c = torch.where(se > st, 1.0, torch.where(se < st, 0.0, 0.5))
            c = torch.where(e == -1, torch.where(t < 0, 0.5, 0.0), c)
            c = torch.where((t < 0) & (e >= 0), torch.ones_like(c), c)
            c = torch.where(e < -1, torch.full_like(c, float("nan")), c)
            o = res[w]
            o["rank"][j], o["cmp"][j] = r.cpu().numpy(), c.cpu().numpy()
            o["s_tgt"][j] = torch.where(t < 0, torch.full_like(st, float("nan")), st).cpu().numpy()
            if topk: o["top"][j] = (s.topk(topk, dim=1).indices + 1).cpu().numpy()
            del s
        del s0, Hh
    if agent: model.train()
    return res


# =====================================================================
# Training loop with early stopping, run cache and results on disk
# =====================================================================
def build_agent(cfg, enc, N):
    m = Agent(N, enc["d"], enc["layers"], enc["heads"], enc["max_len"], enc["dropout"],
              out_heads=HEADS[cfg["algo"]], value=cfg["algo"] == "iql", gate=("full" if cfg.get("gate") == "full" else bool(cfg.get("gate")))).to(DEVICE)
    if cfg.get("nofeat"):                       # ablation: plain ID scorer without the behavioural features
        for p in m.fw.values():
            with torch.no_grad(): p.zero_()
            p.requires_grad_(False)
    return m


def train_and_eval(name, cfg, enc, D, T, EV, ET, out_dir, sel_fn, smoke=False, max_epochs=6, patience=2,
                   batch=128, tau_ema=0.005, max_windows=None, save_model=False):
    """Trains one configuration, keeps the epoch with the best validation selection score,
    and stores validation results (every epoch) plus test results of the kept epoch.
    Only validation numbers are ever used for selection.

    Robustness: a finished configuration is read from disk (`{name}.json`); a running one is
    checkpointed (`{name}_ckpt.pt`) after every training pass, after every validation, every
    CKPT_MIN minutes and when the session deadline is reached, and it continues from there when the
    notebook is re-run. A GPU out-of-memory error splits each batch into smaller parts whose
    gradients are accumulated, so training continues instead of crashing. GPU memory is freed
    when the configuration ends, also after an error."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{name}.json"; ck = out_dir / f"{name}_ckpt.pt"
    if f.exists() and not smoke:
        return json.loads(f.read_text())
    model = target = opt = best_state = X = None
    try:
        free_gpu()
        seed_all(cfg.get("seed", 0))
        N = D["N"]
        model = build_agent(cfg, enc, N)
        target = copy.deepcopy(model).eval() if cfg["algo"] in ("cql", "iql") else None
        if target is not None:
            for p in target.parameters(): p.requires_grad_(False)
        fw = [p for n_, p in model.named_parameters() if n_.startswith("fw.") and p.requires_grad]
        rest = [p for n_, p in model.named_parameters() if not n_.startswith("fw.") and p.requires_grad]
        opt = torch.optim.Adam([{"params": rest}, {"params": fw, "lr": 10 * enc["lr"]}], lr=enc["lr"], betas=(0.9, 0.98))
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
        X = train_windows(D, enc["max_len"])
        if max_windows: X = X[:max_windows]
        head = RANK_HEAD[cfg["algo"]]
        st = dict(ep=0, pos=0, perm=None, tot=0.0, steps=0, hist=[], best=-np.inf, bad=0, done=False,
                  micro=1, minutes=0.0, ep_minutes=0.0, trained=False)
        if ck.exists() and not smoke:
            c = torch.load(ck, map_location=DEVICE, weights_only=False)
            model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
            if target is not None: target.load_state_dict(c["target"])
            best_state = c["best_state"]; st.update(c["st"])
            np.random.set_state(c["rng_np"]); torch.set_rng_state(c["rng_torch"])
            if DEVICE == "cuda" and c.get("rng_cuda") is not None: torch.cuda.set_rng_state(c["rng_cuda"])
            del c; free_gpu()
            tick(f"{name}: resumed from checkpoint at epoch {st['ep'] + 1}, step {st['steps']:,}"
                 + (" (training finished, test pass left)" if st["done"] else ""))
        clock = [time.time()]

        def spent():
            # adds the wall time since the last call to the run and epoch totals
            dt = (time.time() - clock[0]) / 60; clock[0] = time.time()
            st["minutes"] += dt; st["ep_minutes"] += dt

        def save_ckpt():
            spent()
            if smoke: return
            _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                          "target": target.state_dict() if target is not None else None, "best_state": best_state,
                          "st": st, "rng_np": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                          "rng_cuda": torch.cuda.get_rng_state() if DEVICE == "cuda" else None}, ck)

        while not st["done"]:
            model.train()
            if st["perm"] is None:
                st.update(perm=np.random.permutation(len(X)), pos=0, tot=0.0, steps=0, ep_minutes=0.0, trained=False)
            perm = st["perm"]; t_ck = time.time()
            while st["pos"] < len(perm):
                R = torch.from_numpy(X[perm[st["pos"]:st["pos"] + batch]]).to(DEVICE)
                while True:
                    try:
                        opt.zero_grad(set_to_none=True); ltot = 0.0
                        for Rc in torch.tensor_split(R, min(st["micro"], len(R))):
                            loss, logs = loss_fn(model, target, T, Rc, cfg, N)
                            loss = loss * (len(Rc) / len(R))
                            scaler.scale(loss).backward(); ltot += float(loss.detach())
                            del loss
                        break
                    except RuntimeError as e:
                        if not is_oom(e): raise
                    # out of GPU memory: free everything of this step and retry it in smaller parts
                    loss = None; opt.zero_grad(set_to_none=True); free_gpu()
                    st["micro"] *= 2
                    if st["micro"] > len(R):
                        raise RuntimeError(f"{name}: out of GPU memory even with one window per part")
                    tick(f"{name}: GPU out of memory, now splitting every batch into {st['micro']} parts")
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                if not np.isfinite(ltot):
                    raise FloatingPointError(f"{name}: loss is not finite at epoch {st['ep'] + 1}, step {st['steps']}")
                st["tot"] += ltot; st["steps"] += 1; st["pos"] += batch
                if target is not None:
                    with torch.no_grad():
                        for p, pt in zip(model.parameters(), target.parameters()):
                            pt.mul_(1 - tau_ema).add_(p.detach(), alpha=tau_ema)
                if DEADLINE is not None and time.time() > DEADLINE:
                    save_ckpt()
                    raise SessionEnd(f"Session time budget reached during {name} (epoch {st['ep'] + 1}, step "
                                     f"{st['steps']:,}); checkpoint saved. Save Version, attach this notebook's "
                                     f"output as an input and re-run: it continues from here.")
                if (time.time() - t_ck) / 60 > CKPT_MIN:
                    save_ckpt(); t_ck = time.time()
            if not st["trained"]:
                st["trained"] = True; save_ckpt()          # the training pass is safe before validation starts
            res = summarise(evaluate(model, head, D, T, EV), EV)
            score = sel_fn(res); k = max(st["steps"], 1); spent()
            st["hist"].append({"epoch": st["ep"] + 1, "loss": st["tot"] / k, "select": score, "minutes": st["ep_minutes"], **res})
            tick(f"{name} epoch {st['ep'] + 1}: loss {st['tot'] / k:.4f} | select {score:.4f} | val Listen+ NDCG@10 "
                 f"{res['listen+|NDCG@10']:.4f} | takeover NDCG@10 {res['takeover|NDCG@10']:.4f} | "
                 f"AUC takeover {res['auc_takeover']:.3f} | {st['ep_minutes']:.1f} min")
            if score > st["best"]:
                st["best"], st["bad"] = score, 0
                best_state = {k_: v.detach().to("cpu", copy=True) for k_, v in model.state_dict().items()}
            else:
                st["bad"] += 1
                if st["bad"] >= patience: st["done"] = True
            st["ep"] += 1; st["perm"] = None
            if st["ep"] >= max_epochs: st["done"] = True
            save_ckpt()

        hist = st["hist"]
        model.load_state_dict(best_state)
        if save_model:
            # the kept model (half precision, about 0.5 GB), for later evaluations such as the official Yambda protocol
            _save_atomic({"state": {k_: (v.half() if v.is_floating_point() else v) for k_, v in best_state.items()},
                          "cfg": cfg, "enc": enc, "feat_ctx": FEAT_CTX, "name": name}, out_dir / f"{name}_model.pt")
        best_ep = int(np.argmax([h["select"] for h in hist]))
        out_t = evaluate(model, head, D, T, ET, topk=10); spent()
        result = {"name": name, "cfg": cfg, "enc": enc, "best_epoch": best_ep + 1, "select": st["best"],
                  "val": {k_: v for k_, v in hist[best_ep].items() if "|" in k_ or k_.startswith("auc")},
                  "history": hist, "test": summarise(out_t, ET, D), "minutes": st["minutes"]}
        np.savez_compressed(out_dir / f"{name}_test.npz", rank=out_t["rank"].astype(np.float32),
                            cmp=out_t["cmp"].astype(np.float32), s_tgt=out_t["s_tgt"].astype(np.float32),
                            top=out_t["top"].astype(np.int32))
        if not smoke:
            f.write_text(json.dumps(result, default=float))
            ck.unlink(missing_ok=True)                    # the finished result replaces the checkpoint
        return result
    finally:
        del model, target, opt, best_state, X
        free_gpu()


def results_table(results, cols, split="val"):
    return pd.DataFrame({r["name"]: {c: r[split].get(c, np.nan) for c in cols} for r in results}).T
