"""One-off: builds demo/live/cache.npz from processed/ (catalogue, popularity, sequential-rules table, takeover rows).
Same definitions as rlcore.load_data / build_successors, but computed in chunks so it fits in a few GB of RAM.
Run:  python -I demo/live/build_cache.py"""
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp, time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
t0 = time.time()
tick = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

pf = pq.ParquetFile(R / "processed/listens.parquet")
uid, item, sess, spl = [], [], [], []
for b in pf.iter_batches(batch_size=4_000_000, columns=["uid", "item_id", "session_id", "split"]):
    uid.append(b.column("uid").to_numpy().astype(np.int32)); item.append(b.column("item_id").to_numpy().astype(np.int32))
    sess.append(b.column("session_id").to_numpy().astype(np.int32))
    s = b.column("split"); names = np.array(s.dictionary.to_pylist())
    spl.append((names[s.indices.to_numpy()] == "train"))
uid, item, sess, train = map(np.concatenate, (uid, item, sess, spl)); n = len(uid)
tick(f"read {n:,} rows")

train_items = np.unique(item[train]); N = len(train_items); tick(f"catalogue N = {N:,}")
k = np.minimum(np.searchsorted(train_items, item), N - 1)
iidx = np.where(train_items[k] == item, k + 1, 0).astype(np.int32); del k
pop = np.bincount(iidx[train], minlength=N + 1).astype(np.int64)

# sequential rules: successors within 3 steps in the same training session, weight 1/gap (rlcore.build_successors)
ok = train & (iidx > 0)
S = None; CH = 4_000_000
for gap in (1, 2, 3):
    for a in range(0, n - gap, CH):
        b = min(a + CH, n - gap)
        i = a + np.flatnonzero(ok[a:b] & ok[a + gap:b + gap] & (sess[a:b] == sess[a + gap:b + gap]))
        C = sp.csr_matrix((np.full(len(i), 1.0 / gap, np.float32), (iidx[i], iidx[i + gap])), shape=(N + 1, N + 1))
        S = C if S is None else S + C
    tick(f"gap {gap} done")
S = S.tocsr(); S.sum_duplicates()
rows = np.repeat(np.arange(N + 1), np.diff(S.indptr))
o = np.lexsort((-S.data, rows)); rk = np.arange(len(o)) - S.indptr[rows[o]]
keep = rk < 50; kk = o[keep]
succ_idx = np.zeros((N + 1, 50), np.int32); succ_val = np.zeros((N + 1, 50), np.float32)
succ_idx[rows[kk], rk[keep]] = S.indices[kk]; succ_val[rows[kk], rk[keep]] = np.log1p(S.data[kk])
tick("successor table built")

first = np.r_[True, uid[1:] != uid[:-1]]
users = uid[first]; starts = np.flatnonzero(first)
runs = pd.read_parquet(R / "processed/runs.parquet", columns=["chosen_idx", "takeover_broad", "cut_by_split"])
tk_rows = runs.chosen_idx.to_numpy()[runs.takeover_broad.to_numpy() & ~runs.cut_by_split.to_numpy()].astype(np.int64)
np.savez_compressed(Path(__file__).with_name("cache.npz"), train_items=train_items, pop=pop, succ_idx=succ_idx, succ_val=succ_val,
                    users=users, starts=starts, n_rows=np.array([n]), tk_rows=tk_rows)
tick("saved cache.npz")
