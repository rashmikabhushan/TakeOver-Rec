"""Live scorer: loads one listener's rows and scores the full catalogue with the trained model (rlcore code),
the History baseline, sequential rules and popularity. Needs demo/live/cache.npz (build_cache.py) and the model file."""
import sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
import rlcore as rc

torch.set_num_threads(max(1, torch.get_num_threads()))
MODEL_FILE = R / "demo/full/iql_BC_model.pt"
CACHE = Path(__file__).with_name("cache.npz")
COLS = ["uid", "ts", "item_id", "is_organic", "played_ratio_pct", "liked", "disliked", "split"]
SPLITS = ["train", "val", "gap", "test"]


class Live:
    def __init__(self, model_file=MODEL_FILE):
        c = np.load(CACHE)
        self.items, self.pop = c["train_items"], c["pop"]; self.N = len(self.items)
        self.users, self.starts, self.n_rows, self.tk = c["users"], c["starts"], int(c["n_rows"][0]), set(c["tk_rows"].tolist())
        self.succ_idx = torch.from_numpy(c["succ_idx"]).long(); self.succ_val = torch.from_numpy(c["succ_val"])
        self.pf = pq.ParquetFile(R / "processed/listens.parquet")
        rg = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.metadata.num_row_groups)]
        self.rg_end = np.cumsum(rg)
        pk = torch.load(model_file, map_location="cpu", weights_only=False)
        rc.FEAT_CTX = pk["feat_ctx"]
        self.model = rc.build_agent(pk["cfg"], pk["enc"], self.N)
        self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in pk["state"].items()})
        self.model.eval(); self.head = rc.RANK_HEAD[pk["cfg"]["algo"]]; self.name = pk["name"]
        self._cache = {}

    # ---------------------------------------------------------------- data
    def user_rows(self, uid):
        j = int(np.searchsorted(self.users, uid))
        if j >= len(self.users) or self.users[j] != uid: raise KeyError(f"user {uid} not found")
        a = int(self.starts[j]); b = int(self.starts[j + 1]) if j + 1 < len(self.starts) else self.n_rows
        g0, g1 = int(np.searchsorted(self.rg_end, a, "right")), int(np.searchsorted(self.rg_end, b - 1, "right"))
        t = self.pf.read_row_groups(list(range(g0, g1 + 1)), columns=COLS)
        off = a - (int(self.rg_end[g0 - 1]) if g0 else 0)
        return a, t.slice(off, b - a)

    def load(self, uid):
        if uid in self._cache: return self._cache[uid]
        a, t = self.user_rows(uid)
        col = lambda c: t.column(c).to_numpy(zero_copy_only=False)
        item = col("item_id").astype(np.int64); n = len(item)
        sp = t.column("split").combine_chunks(); names = np.array(sp.dictionary.to_pylist())
        split = names[sp.indices.to_numpy(zero_copy_only=False)]
        k = np.minimum(np.searchsorted(self.items, item), self.N - 1)
        iidx = np.where(self.items[k] == item, k + 1, 0).astype(np.int64)
        org, ratio = col("is_organic").astype(np.int8), col("played_ratio_pct").astype(np.int16)
        liked, dis = col("liked").astype(bool), col("disliked").astype(bool)
        D = dict(ts=col("ts").astype(np.int64), N=self.N, pop=self.pop, urow=np.zeros(n, np.int64), row_start=np.zeros(n, np.int64))
        T = dict(iidx=torch.from_numpy(iidx), ts=torch.from_numpy(D["ts"]),
                 org_tok=torch.from_numpy((org + 1).astype(np.int8)),
                 share_tok=torch.from_numpy((np.minimum(ratio, 100) // 10 + 1).astype(np.int8)),
                 fb_tok=torch.from_numpy((1 + liked + 2 * dis).astype(np.int8)),
                 succ_idx=self.succ_idx, succ_val=self.succ_val)
        test = np.flatnonzero(split == "test")
        U = dict(uid=uid, start=a, D=D, T=T, item=item, iidx=iidx, org=org, ratio=ratio, liked=liked, split=split, test=test,
                 takeover=np.array([(a + int(p)) in self.tk for p in test], bool))
        self._cache = {uid: U}                       # keep one listener in memory
        return U

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def score(self, U, p, ws=(0.0, 2.0)):
        """Scores of every catalogue track at local row p: dict name -> 1-D tensor (N)."""
        D, T = U["D"], U["T"]; P = np.array([p])
        rc.DEVICE = "cpu"
        Hh = rc.hist_scores(D, T, P)[0]
        tie = 1e-6 * torch.log1p(torch.from_numpy(self.pop[1:]).float())
        W = rc.window_tensors(D, T, P, self.model.max_len)
        H = self.model.encode(W["it"], W["og"], W["sh"], W["fb"])
        s_model = self.model.score_all(H[:, -1].float(), self.head, W["xf"], W["tf"], W["tnow"], T)[0]
        last = T["iidx"][p - 1] if p - 1 >= 0 else torch.tensor(0)
        sc, sv = self.succ_idx[last], self.succ_val[last] * float(last > 0)
        s_sr = torch.zeros(self.N).scatter_add_(0, (sc - 1).clamp(min=0), sv * (sc > 0).float()) + tie
        out = {"MostPop": torch.from_numpy(np.log1p(self.pop[1:]).astype(np.float32)), "SeqRules": s_sr, "History": tie + Hh}
        for w in ws: out[f"Ours_w{w:g}"] = s_model + w * Hh
        out["Model"] = s_model
        return out

    def top(self, s, k=10):
        return (s.topk(k).indices + 1).numpy()

    def raw(self, idx): return self.items[np.asarray(idx) - 1]
