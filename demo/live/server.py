"""Live demo server (standard library only): serves web/index.html and a small JSON API backed by the trained model.
Run:  python demo\\live\\server.py   then open http://127.0.0.1:7860"""
import json, re, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scorer import Live

L = Live()
LOCK = threading.Lock()
DEMO = [{"uid": 304500, "name": "User 1"}, {"uid": 947700, "name": "User 2"}, {"uid": 772000, "name": "User 3"}]
DEFAULT = {}
SYSTEMS = [("ours", "Ours (RL + history)"), ("history", "Personal history"), ("seq", "Sequential rules"), ("pop", "Most popular")]


def alias(U, raw):
    d = U.setdefault("alias", {})
    return d.setdefault(int(raw), len(d) + 1)


def card(U, p):
    return dict(t=alias(U, U["item"][p]), id=int(U["item"][p]), pct=int(min(U["ratio"][p], 100)), rec=bool(U["org"][p] == 0), like=bool(U["liked"][p]))


def kind(U, i):
    p = int(U["test"][i])
    return "takeover" if U["takeover"][i] else ("recommended" if U["org"][p] == 0 else "own")


def default_moment(uid, U):
    if uid in DEFAULT: return DEFAULT[uid]
    first = int(np.argmax(U["takeover"])) if U["takeover"].any() else 0
    for i in np.flatnonzero(U["takeover"]):                       # open on the first takeover the model catches
        p = int(U["test"][i]); S = L.score(U, p, ws=(2.0,))
        if int(U["iidx"][p]) in L.top(S["Ours_w2"], 10): first = int(i); break
    DEFAULT[uid] = first
    return first


def api_users():
    out = []
    for u in DEMO:
        U = L.load(u["uid"])
        out.append(dict(u, plays=int(len(U["item"])), moments=int(len(U["test"])), takeovers=int(U["takeover"].sum())))
    return out


SHOW_F = HERE / "showcase_cache.json"
SHOW = json.loads(SHOW_F.read_text()) if SHOW_F.exists() else {}


def tiers(uid, U):
    """Per moment: 2 = our list had the chosen song and every baseline missed it; 1 = we had it and Sequential rules and
    Most popular missed it (History may have caught it); 0 = neither. Uses the default blend w = 2."""
    key = str(uid)
    if key in SHOW: return SHOW[key]
    out = []
    for p in U["test"]:
        p = int(p); tgt = int(U["iidx"][p]); S = L.score(U, p, ws=(2.0,))
        top = {k: set(L.top(S[v]).tolist()) for k, v in {"o": "Ours_w2", "h": "History", "s": "SeqRules", "p": "MostPop"}.items()}
        out.append(2 if tgt in top["o"] and tgt not in (top["h"] | top["s"] | top["p"]) else
                   1 if tgt in top["o"] and tgt not in (top["s"] | top["p"]) else 0)
    SHOW[key] = out; SHOW_F.write_text(json.dumps(SHOW))
    return out


def api_moments(uid):
    U = L.load(uid)
    if len(U["test"]) == 0: raise ValueError("this user has no test-day listening")
    t = tiers(uid, U)
    first = next((i for i, v in enumerate(t) if v == 2), next((i for i, v in enumerate(t) if v == 1), None))
    return dict(uid=uid, plays=int(len(U["item"])), takeovers=int(U["takeover"].sum()),
                moments=[dict(i=i, kind=kind(U, i), tier=t[i]) for i in range(len(U["test"]))],
                default=first if first is not None else default_moment(uid, U))


def api_score(uid, i, w):
    t0 = time.time()
    U = L.load(uid); p = int(U["test"][i]); tgt = int(U["iidx"][p])
    S = L.score(U, p, ws=(float(w),))
    before = U["iidx"][:p]
    last = int(U["iidx"][p - 1]) if p > 0 else 0
    follows = set(L.succ_idx[last][L.succ_val[last] > 0].tolist()) if last else set()
    keys = {"ours": f"Ours_w{w:g}", "history": "History", "seq": "SeqRules", "pop": "MostPop"}
    systems = {}
    for k, key in keys.items():
        s = S[key]; top = L.top(s, 10)
        rank = int((s > s[tgt - 1]).sum()) + 1 if tgt > 0 else None
        items = []
        for ix in top:
            n = int((before == ix).sum())
            items.append(dict(t=alias(U, L.raw(ix)), id=int(L.raw(ix)), n=n, follows=int(ix) in follows, target=int(ix) == tgt))
        systems[k] = dict(items=items, rank=rank, hit=tgt in top)
    base_ids = {x["id"] for k in ("history", "seq", "pop") for x in systems[k]["items"]}
    for x in systems["ours"]["items"]: x["unique"] = x["id"] not in base_ids      # songs none of the baselines had in their top 10
    ctx = [card(U, q) for q in range(max(0, p - 7), p)]
    nxt = card(U, p)
    return dict(ctx=ctx, next=nxt, kind=kind(U, i), prior=int((before == tgt).sum()) if tgt else 0,
                systems=systems, catalogue=int(L.N), ms=int((time.time() - t0) * 1000), in_catalogue=tgt > 0)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, (HERE / "web/index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/avatars/"):
                name = u.path.split("/")[-1]
                f = HERE / "web/avatars" / name
                if re.fullmatch(r"u[0-9]\.svg", name) and f.is_file():
                    return self.send(200, f.read_bytes(), "image/svg+xml")
                return self.send(404, {"error": "not found"})
            with LOCK:
                if u.path == "/api/users": return self.send(200, api_users())
                if u.path == "/api/moments": return self.send(200, api_moments(int(q["uid"])))
                if u.path == "/api/score": return self.send(200, api_score(int(q["uid"]), int(q["i"]), float(q.get("w", 2))))
            self.send(404, {"error": "not found"})
        except KeyError:
            self.send(404, {"error": "user id not found in the dataset"})
        except Exception as e:
            self.send(400, {"error": str(e)})


if __name__ == "__main__":
    for u in DEMO:                                                  # fills showcase_cache.json once (about 15 s per listener)
        tiers(u["uid"], L.load(u["uid"]))
    print("ready: http://127.0.0.1:7860", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 7860), H).serve_forever()
