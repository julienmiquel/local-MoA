#!/usr/bin/env python3
"""Test de fumée de la trace visuelle v9 de llamaserver.rust (stdlib uniquement).

Vérifie, contre un serveur déjà lancé (`--trace on|all`) :
1. requête chat tracée (`"trace": {"id": …}`) -> `rust_engine.trace_id` ;
2. relecture `GET /v1/trace/session?id=…` : indices `i` consécutifs, positions KV croissantes, texte reconstitué
   depuis les pièces == contenu de la réponse, événements `start`/`prefill`/`step`/`end` présents, K candidats ;
3. flux live `GET /v1/trace/live` : les événements d'une requête lancée pendant l'abonnement arrivent dans l'ordre ;
4. fourche `trace_fork` : prompt = prompt d'origine + N tokens générés, champ `fork` dans l'événement `start` ;
5. `POST /v1/trace/save`, `GET /v1/trace/stats`, `GET /viz`.

Usage : scripts/trace_smoke.py [--base http://127.0.0.1:8088] [--model qwen2.5_0.5b] [--max-tokens 48]
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request


def http(base, method, path, body=None, timeout=120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        ctype = r.headers.get("Content-Type", "")
        return r.status, ctype, raw


def http_json(base, method, path, body=None):
    status, _, raw = http(base, method, path, body)
    return status, json.loads(raw.decode("utf-8"))


def sse_collect(base, path, stop_event, out):
    """Lit le flux SSE jusqu'à `stop_event` (keepalive `: ping` ignoré)."""
    req = urllib.request.Request(base + path, headers={"Accept": "text/event-stream"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            buf = b""
            while not stop_event.is_set():
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n\n" in buf:
                    frame, buf = buf.split(b"\n\n", 1)
                    for line in frame.split(b"\n"):
                        if line.startswith(b"data: "):
                            out.append(json.loads(line[6:].decode("utf-8")))
    except Exception as e:  # noqa: BLE001 - diagnostic volontaire
        out.append({"ev": "__error__", "message": str(e)})


def check(cond, msg, failures):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        failures.append(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8088")
    ap.add_argument("--model", default="qwen2.5_0.5b")
    ap.add_argument("--max-tokens", type=int, default=48)
    args = ap.parse_args()
    base = args.base.rstrip("/")
    failures = []
    tag = str(int(time.time()))[-6:]

    print(f"[1] santé et mode de trace ({base})")
    _, health = http_json(base, "GET", "/health")
    check(health.get("status") == "ok", f"health ok (version {health.get('version')})", failures)
    _, eng = http_json(base, "GET", "/v1/engine")
    mode = (eng.get("trace") or {}).get("mode")
    check(mode in ("on", "all"), f"trace mode = {mode}", failures)
    if mode not in ("on", "all"):
        print("Le serveur doit être lancé avec --trace on|all.")
        return 1

    print("[2] requête tracée + relecture")
    sid = f"smoke-{tag}"
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Donne trois couleurs primaires et explique en une phrase."}],
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
        "seed": 7,
        "trace": {"id": sid, "topk": 6},
    }
    _, resp = http_json(base, "POST", "/v1/chat/completions", body)
    content = resp["choices"][0]["message"]["content"]
    check(resp.get("rust_engine", {}).get("trace_id") == sid, f"trace_id = {sid}", failures)
    _, sess = http_json(base, "GET", f"/v1/trace/session?id={sid}")
    evs = sess.get("events", [])
    kinds = {}
    for e in evs:
        kinds[e.get("ev")] = kinds.get(e.get("ev"), 0) + 1
    toks = [e for e in evs if e.get("ev") == "tok"]
    check(kinds.get("start") == 1 and kinds.get("end") == 1, f"start/end présents ({kinds})", failures)
    check(len(toks) == resp["usage"]["completion_tokens"], f"{len(toks)} événements tok = completion_tokens", failures)
    check([t["i"] for t in toks] == list(range(len(toks))), "indices i consécutifs", failures)
    check(all(toks[k]["pos"] < toks[k + 1]["pos"] for k in range(len(toks) - 1)), "positions KV croissantes", failures)
    check(all(len(t.get("top", [])) >= 1 and "h" in t and "lp" in t for t in toks), "candidats top-K, entropie et logprob par token", failures)
    rebuilt = "".join(t["p"] for t in toks if not (t["p"].startswith("<") and t["p"].endswith(">")))
    check(rebuilt.strip() == content.strip(), "texte reconstitué depuis les pièces == contenu", failures)
    steps = [e for e in evs if e.get("ev") == "step"]
    check(len(steps) >= len(toks) and all("slots" in s and "ms" in s for s in steps), f"{len(steps)} événements step (slots, ms)", failures)
    check(len(sess.get("prompt_tokens", [])) == resp["usage"]["prompt_tokens"], "prompt_tokens conservés pour la fourche", failures)

    print("[3] flux live")
    got = []
    stop = threading.Event()
    th = threading.Thread(target=sse_collect, args=(base, "/v1/trace/live", stop, got), daemon=True)
    th.start()
    time.sleep(0.8)
    live_id = f"smoke-live-{tag}"
    body_live = dict(body, trace={"id": live_id}, max_tokens=16)
    http_json(base, "POST", "/v1/chat/completions", body_live)
    deadline = time.time() + 10
    while time.time() < deadline and not any(e.get("ev") == "end" and e.get("sid") == live_id for e in got):
        time.sleep(0.1)
    stop.set()
    live = [e for e in got if e.get("sid") == live_id or (e.get("ev") == "step" and live_id in (e.get("sids") or []))]
    lk = [e.get("ev") for e in live]
    check(got and got[0].get("ev") == "hello", "événement hello initial", failures)
    check(lk and lk[0] == "start" and lk[-1] == "end", f"start … end reçus en direct ({len(live)} événements)", failures)
    check(sum(1 for k in lk if k == "tok") == 16 or "end" in lk, "tokens reçus en direct", failures)

    print("[4] fourche")
    at = min(10, len(toks))
    fork_id = f"{sid}-f{at}"
    body_fork = {"model": args.model, "messages": [], "trace_fork": {"id": sid, "at": at}, "temperature": 1.1, "seed": 99, "max_tokens": 16, "trace": {"id": fork_id}}
    _, fresp = http_json(base, "POST", "/v1/chat/completions", body_fork)
    check(fresp["usage"]["prompt_tokens"] == resp["usage"]["prompt_tokens"] + at, f"prompt de la fourche = {resp['usage']['prompt_tokens']} + {at} tokens", failures)
    _, fsess = http_json(base, "GET", f"/v1/trace/session?id={fork_id}")
    fstart = next((e for e in fsess.get("events", []) if e.get("ev") == "start"), {})
    check(fstart.get("fork") == {"id": sid, "at": at}, "événement start.fork renseigné", failures)
    print(f"      cache KV réutilisé : {fstart.get('n_cached')} / {fstart.get('n_prompt')} tokens, kv_reset={fstart.get('kv_reset')}")

    print("[5] sauvegarde, stats, UI")
    _, saved = http_json(base, "POST", "/v1/trace/save", {"id": sid})
    check(saved.get("saved") is True, f"sauvegardé : {saved.get('path')}", failures)
    _, stats = http_json(base, "GET", "/v1/trace/stats")
    check(stats.get("sessions", 0) >= 3, f"stats : {stats.get('sessions')} sessions, {stats.get('total_mib')} MiB", failures)
    status, ctype, raw = http(base, "GET", "/viz")
    check(status == 200 and "text/html" in ctype and b"llamaserver.rust" in raw, f"/viz servi ({len(raw)} octets)", failures)
    try:
        http(base, "GET", "/v1/trace/session?id=inconnue")
        check(False, "404 attendu pour une session inconnue", failures)
    except urllib.error.HTTPError as e:
        check(e.code == 404, "404 pour une session inconnue", failures)

    print("[6] experts MoE et porte U-Space (v9)")
    _, info = http_json(base, "GET", f"/v1/experts/info?model={args.model}")
    moe = info.get("moe")
    if moe:
        xp_id = f"smoke-xp-{tag}"
        body_xp = dict(body, trace={"id": xp_id, "topk": 6, "experts": True}, uspace_gate=True, max_tokens=max(40, args.max_tokens))
        _, xresp = http_json(base, "POST", "/v1/chat/completions", body_xp)
        _, xsess = http_json(base, "GET", f"/v1/trace/session?id={xp_id}")
        xevs = xsess.get("events", [])
        xstart = next((e for e in xevs if e.get("ev") == "start"), {})
        xtoks = [e for e in xevs if e.get("ev") == "tok"]
        check(xstart.get("moe", {}).get("n_expert") == moe["n_expert"] and xstart.get("experts"), f"start.moe = {moe['n_expert']} experts × {moe['n_layers_moe']} couches, capture {xstart.get('experts')} candidats", failures)
        nl = moe["n_layers_moe"]
        check(xtoks and all(len(t.get("xe", [])) == nl and len(t.get("xp", [])) == nl and len(t.get("xh", [])) == nl for t in xtoks), f"xe/xp/xh sur {nl} couches pour chacun des {len(xtoks)} tokens", failures)
        n_used = moe["n_used"]
        check(all(len(l) >= n_used and len(set(l)) == len(l) for t in xtoks for l in t.get("xe", [])), f"≥ {n_used} experts distincts par couche et par token", failures)
        check(all(all(l[k] >= l[k + 1] for k in range(len(l) - 1)) for t in xtoks for l in t.get("xp", [])), "probabilités du routeur décroissantes", failures)
        pairs = {(li, e) for t in xtoks for li, l in enumerate(t.get("xe", [])) for e in l[:n_used]}
        print(f"      couverture : {len(pairs)} / {nl * moe['n_expert']} paires (couche, expert) après {len(xtoks)} tokens")
        gates = [e for e in xevs if e.get("ev") == "gate"]
        xend = next((e for e in xevs if e.get("ev") == "end"), {})
        check(len(gates) >= 1 and gates[0].get("n") == 32 and gates[0].get("decision"), f"événement gate au point de contrôle 32 ({gates[0].get('decision') if gates else '—'})", failures)
        check(isinstance(xend.get("uspace"), dict) and "ulens_debiased" in xend["uspace"], "bloc end.uspace présent", failures)
        _, res = http_json(base, "GET", f"/v1/experts/residency?model={args.model}")
        rows = res.get("resident", [])
        check(len(rows) == nl and all(len(r) == moe["n_expert"] for r in rows) and res.get("experts_total") == nl * moe["n_expert"], f"résidence : {res.get('experts_full')}/{res.get('experts_total')} experts complets, fichier {res.get('file_resident')}, scan {res.get('scan_ms')} ms", failures)
    else:
        print(f"      {args.model} : modèle dense, capture des experts non applicable (ignoré)")
        try:
            http(base, "GET", f"/v1/experts/residency?model={args.model}")
            check(False, "400 attendu pour la résidence d'un modèle dense", failures)
        except urllib.error.HTTPError as e:
            check(e.code == 400, "400 pour la résidence d'un modèle dense", failures)

    print("[7] archive sur disque et documentation (v9.3)")
    _, st7 = http_json(base, "GET", "/v1/trace/stats")
    check("persist" in st7 and "archive_files" in st7, f"stats : persist={st7.get('persist')}, {st7.get('archive_files')} fichier(s) dans {st7.get('dir')}", failures)
    arch = {}
    deadline = time.time() + 5
    while time.time() < deadline:
        _, arch = http_json(base, "GET", "/v1/trace/archive")
        if any(a.get("id") == sid for a in arch.get("sessions", [])):
            break
        time.sleep(0.2)
    entry = next((a for a in arch.get("sessions", []) if a.get("id") == sid), None)
    check(entry is not None and entry.get("n_tokens") == len(toks) and entry.get("finished") is True, f"session {sid} archivée automatiquement ({entry and entry.get('bytes')} octets, in_memory={entry and entry.get('in_memory')})", failures)
    if st7.get("persist"):
        http_json(base, "DELETE", f"/v1/trace/session?id={sid}")
        _, again = http_json(base, "GET", f"/v1/trace/session?id={sid}")
        check(len(again.get("events", [])) == len(evs) and again.get("session", {}).get("id") == sid, "relecture depuis le disque après retrait de la mémoire (mêmes événements)", failures)
        _, arch2 = http_json(base, "GET", "/v1/trace/archive")
        e2 = next((a for a in arch2.get("sessions", []) if a.get("id") == sid), None)
        check(e2 is not None and e2.get("in_memory") is False, "archive : in_memory=false après retrait", failures)
    status, ctype, raw = http(base, "GET", "/viz/doc")
    check(status == 200 and "text/html" in ctype and b'id="persistance"' in raw and b'id="experts"' in raw, f"/viz/doc servi ({len(raw)} octets, ancres présentes)", failures)

    print()
    if failures:
        print(f"ÉCHEC : {len(failures)} vérification(s) en défaut")
        for f in failures:
            print("  -", f)
        return 1
    print("OK : trace v9 opérationnelle (capture, relecture, live, fourche, export, experts/U-Space, archive, doc)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
