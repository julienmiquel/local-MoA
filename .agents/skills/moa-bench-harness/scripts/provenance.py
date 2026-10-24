#!/usr/bin/env python3
"""
provenance.py — Empreinte de provenance d'un run du harnais MoA (skill `moa-bench-harness`).

Pourquoi (revue critique du 2026-10-24, §3.7 et §5.1) : 61 runs portaient le même `git_sha` alors que 212 fichiers
étaient modifiés hors commit, et `meta.json` ne disait ni le moteur, ni sa version, ni ses options.

`collect_provenance()` renvoie un dict JSON-sérialisable :
  * git : sha, branche, tag le plus proche, état sale, `diff_sha256` = sha256(`git diff HEAD --binary` + (chemin, sha256)
    des fichiers non suivis non ignorés). Les fichiers « neutres » écrits par le harnais ou par les rapports
    (`NEUTRAL_GLOBS` : journaux `output/research/*.jsonl`, cache du juge, rapports datés, traces…) sont exclus :
    ils n'influencent pas la génération et rendraient sinon l'arbre « sale » après chaque run ;
  * python, sha256 des scripts du harnais, sha256 du preset llama-server (`LLAMA_MODELS_PRESET` ou défaut) ;
  * moteur : `LLAMA_SERVER_ENGINE` (défaut cpp), binaire, sha256, sortie `--version` (timeout 10 s, échec toléré).
    llama-server-rs n'est PAS exécuté : il ignore les options inconnues et démarrerait un serveur ; sa version vient
    de `rust_llama_server/Cargo.toml` ;
  * variables d'environnement LLAMA_* / MOA_* (valeurs secrètes masquées) ;
  * lignes de commande des processus llama-server / llama-server-rs actifs (ps).

`write_dirty_artifacts()` écrit `code_diff.patch` (diff suivi + fichiers non suivis en patch « new file »,
applicable par `git apply` sur le commit) et `untracked_files.txt` dans le dossier du run.

Usage autonome :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/provenance.py [--json] [--no-version]
Variable : MOA_PROVENANCE_NO_VERSION=1 désactive l'appel `--version` du binaire.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
PROVENANCE_VERSION = 1
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

# Chemins écrits par le harnais, les rapports ou les outils d'audit : exclus de l'état « sale » et du diff_sha256.
# Les registres lus par les architectures (output/tool_registry/, sceaux output/research/*.json) NE sont PAS neutres.
NEUTRAL_GLOBS: Tuple[str, ...] = (
    "output/moa_runs/**",
    "output/judge_cache/**",
    "output/traces/**",
    "output/research/*.jsonl",
    "output/leak_probe/**",
    "output/leak_scan/**",
    "output/images/**",
    "output/*.md",
    "output/*.png",
    "output/*.jpg",
    "output/*.jpeg",
    "output/*.svg",
    "output/*.html",
    "output/*.log",
    "output/[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_*.json",
    "output/tool_registry/*_forge_build_log.json",
    "output/generated_apps/**",
    "local_llm_adk/configs/ollama_models_registry.json",
    "_rapport_index.md",
)
RUST_ENGINE_ALIASES = ("rust", "rs", "llamaserver.rust", "llama-server-rs")
ENV_KEYS_ALWAYS = ("LLAMA_SERVER_ENGINE", "LLAMA_PARALLEL", "LLAMA_MODELS_MAX", "LLAMA_SERVER_PORT")
SECRET_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
UNTRACKED_PATCH_MAX_BYTES = 2 * 1024 * 1024      # au-delà : seule l'empreinte figure dans untracked_files.txt
UNTRACKED_HASH_MAX_BYTES = 1024 ** 3             # au-delà : taille + mtime au lieu du sha256
LIST_CAP = 200
VERSION_TIMEOUT_S = 10.0
_VERSION_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, max_bytes: Optional[int] = None) -> Optional[str]:
    """sha256 en flux ; None si fichier absent, illisible ou plus gros que `max_bytes`."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        if max_bytes is not None and p.stat().st_size > max_bytes:
            return None
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _rel(path: Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def _git(repo_root: Path, args: Sequence[str], *, binary: bool = False, ok_codes: Tuple[int, ...] = (0,),
         timeout: float = 120.0) -> Optional[Any]:
    """Lance git ; renvoie stdout (str ou bytes) ou None si git échoue / est absent."""
    try:
        cp = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, timeout=timeout)
    except Exception:
        return None
    if cp.returncode not in ok_codes:
        return None
    return cp.stdout if binary else cp.stdout.decode("utf-8", "replace")


def neutral_pathspec(neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> List[str]:
    return ["."] + [f":(exclude,glob){g}" for g in neutral_globs]


def _split_z(out: Optional[str]) -> List[str]:
    return [x for x in (out or "").split("\0") if x]


def untracked_files(repo_root: Path = REPO_ROOT, neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> List[str]:
    out = _git(repo_root, ["ls-files", "--others", "--exclude-standard", "-z", "--", *neutral_pathspec(neutral_globs)])
    return sorted(_split_z(out))


def tracked_diff(repo_root: Path = REPO_ROOT, neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> bytes:
    out = _git(repo_root, ["diff", "HEAD", "--binary", "--", *neutral_pathspec(neutral_globs)], binary=True)
    return out or b""


def _untracked_entries(repo_root: Path, paths: Sequence[str]) -> List[Dict[str, Any]]:
    entries = []
    for rel in paths:
        p = Path(repo_root) / rel
        try:
            st = p.stat()
            size, mtime = st.st_size, _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
        except OSError:
            size, mtime = None, None
        entries.append({"path": rel, "sha256": sha256_file(p, UNTRACKED_HASH_MAX_BYTES), "size": size, "mtime": mtime})
    return entries


def _diff_digest(diff: bytes, untracked: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(diff)
    for u in sorted(untracked, key=lambda x: x["path"]):
        fp = u.get("sha256") or f"size={u.get('size')};mtime={u.get('mtime')}"
        h.update(b"\0untracked\0" + u["path"].encode("utf-8") + b"\0" + str(fp).encode("utf-8") + b"\n")
    return h.hexdigest()


def git_state(repo_root: Path = REPO_ROOT, neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> Dict[str, Any]:
    """État git du dépôt (fichiers neutres exclus de `git_dirty`, `dirty_files` et `diff_sha256`)."""
    root = Path(repo_root)
    sha = (_git(root, ["rev-parse", "HEAD"]) or "").strip() or None
    out: Dict[str, Any] = {
        "git_sha": sha, "git_sha_short": sha[:7] if sha else None,
        "branch": (_git(root, ["rev-parse", "--abbrev-ref", "HEAD"]) or "").strip() or None,
        "nearest_tag": (_git(root, ["describe", "--tags", "--abbrev=0"]) or "").strip() or None,
        "describe": (_git(root, ["describe", "--tags", "--always"]) or "").strip() or None,
        "tags_at_head": sorted((_git(root, ["tag", "--points-at", "HEAD"]) or "").split()),
        "neutral_globs": list(neutral_globs), "git_error": None,
    }
    if sha is None:
        out.update({"git_dirty": None, "diff_sha256": None, "diff_bytes": 0, "dirty_files": [], "n_dirty_files": 0,
                    "untracked_files": [], "n_untracked": 0, "neutral_changes": 0,
                    "git_error": "git indisponible ou dépôt sans commit"})
        return out
    spec = neutral_pathspec(neutral_globs)
    diff = tracked_diff(root, neutral_globs)
    names = _split_z(_git(root, ["diff", "HEAD", "--name-status", "-z", "--", *spec]))
    # --name-status -z : alternance statut \0 chemin (\0 chemin2 pour R/C)
    dirty_files: List[str] = []
    i = 0
    while i < len(names):
        status = names[i]
        n_paths = 2 if status[:1] in ("R", "C") else 1
        paths = names[i + 1:i + 1 + n_paths]
        dirty_files.append(f"{status} {' -> '.join(paths)}")
        i += 1 + n_paths
    unt = untracked_files(root, neutral_globs)
    entries = _untracked_entries(root, unt)
    dirty_files += [f"?? {u}" for u in unt]
    all_changed = _split_z(_git(root, ["diff", "HEAD", "--name-only", "-z"]))
    all_untracked = _split_z(_git(root, ["ls-files", "--others", "--exclude-standard", "-z"]))
    relevant = len(dirty_files)
    out.update({
        "git_dirty": bool(diff.strip()) or bool(unt),
        "diff_sha256": _diff_digest(diff, entries),
        "diff_bytes": len(diff),
        "dirty_files": dirty_files[:LIST_CAP], "n_dirty_files": relevant,
        "untracked_files": entries[:LIST_CAP], "n_untracked": len(entries),
        "neutral_changes": max(0, len(all_changed) + len(all_untracked) - relevant),
    })
    return out


def _masked_env(env: Mapping[str, str]) -> Dict[str, Optional[str]]:
    keys = set(ENV_KEYS_ALWAYS) | {k for k in env if k.startswith(("LLAMA_", "MOA_"))}
    out: Dict[str, Optional[str]] = {}
    for k in sorted(keys):
        v = env.get(k)
        out[k] = "***" if (v is not None and SECRET_RE.search(k)) else v
    return out


def _crate_version(repo_root: Path) -> Optional[str]:
    cargo = Path(repo_root) / "rust_llama_server" / "Cargo.toml"
    try:
        text = cargo.read_text(encoding="utf-8")
    except OSError:
        return None
    in_pkg = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_pkg = s == "[package]"
            continue
        m = re.match(r'version\s*=\s*"([^"]+)"', s)
        if in_pkg and m:
            return m.group(1)
    return None


def _resolve_binary(engine_is_rust: bool, repo_root: Path) -> Tuple[str, str]:
    """Binaire actif : get_llama_server_bin() du dépôt si importable, sinon même règle recopiée."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from local_llm_adk.inference.llama_server_manager import get_llama_server_bin  # type: ignore
        return str(get_llama_server_bin()), "local_llm_adk.inference.llama_server_manager.get_llama_server_bin"
    except Exception:
        root = Path(repo_root)
        if engine_is_rust:
            return str(root / "rust_llama_server" / "target" / "release" / "llama-server-rs"), "fallback"
        return str(root / "llama.cpp" / "build" / "bin" / "llama-server"), "fallback"


def _probe_version(binary: Path, sha: Optional[str], timeout: float) -> Dict[str, Any]:
    key = (str(binary), sha or "")
    if key in _VERSION_CACHE:
        return dict(_VERSION_CACHE[key])
    try:
        cp = subprocess.run([str(binary), "--version"], capture_output=True, timeout=timeout)
        text = (cp.stdout + b"\n" + cp.stderr).decode("utf-8", "replace").strip()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        res = {"version": "\n".join(lines[-6:])[:1000] or None,
               "version_probe": "ok" if cp.returncode == 0 else f"exit {cp.returncode}"}
    except subprocess.TimeoutExpired:
        res = {"version": None, "version_probe": f"timeout {timeout:g}s"}
    except Exception as e:  # binaire non exécutable, etc.
        res = {"version": None, "version_probe": f"error: {type(e).__name__}: {e}"[:300]}
    _VERSION_CACHE[key] = dict(res)
    return res


def engine_info(env: Mapping[str, str], repo_root: Path = REPO_ROOT, *, probe_version: bool = True,
                binary_path: Optional[str] = None, version_timeout: float = VERSION_TIMEOUT_S) -> Dict[str, Any]:
    raw = env.get("LLAMA_SERVER_ENGINE")
    eng = (raw or "cpp").strip().lower() or "cpp"
    is_rust = eng in RUST_ENGINE_ALIASES
    if binary_path:
        binary, source = str(binary_path), "explicit"
    else:
        binary, source = _resolve_binary(is_rust, repo_root)
    bp = Path(binary)
    info: Dict[str, Any] = {
        "name": "rust" if is_rust else "cpp", "raw": raw, "binary": _rel(bp, repo_root), "binary_source": source,
        "exists": bp.is_file(), "sha256": None, "size": None, "mtime": None,
        "version": None, "version_probe": None, "crate_version": _crate_version(repo_root) if is_rust else None,
    }
    if info["exists"]:
        st = bp.stat()
        info.update({"sha256": sha256_file(bp), "size": st.st_size,
                     "mtime": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")})
    if not probe_version or str(env.get("MOA_PROVENANCE_NO_VERSION", "")).strip() in ("1", "true", "yes"):
        info["version_probe"] = "disabled"
    elif is_rust:
        info["version_probe"] = "skipped: llama-server-rs ignore --version et démarrerait un serveur (version = Cargo.toml)"
        info["version"] = f"llama-server-rs {info['crate_version']}" if info["crate_version"] else None
    elif not info["exists"]:
        info["version_probe"] = "binary missing"
    else:
        info.update(_probe_version(bp, info["sha256"], version_timeout))
    return info


def llama_processes() -> List[Dict[str, Any]]:
    """Lignes de commande complètes des llama-server / llama-server-rs actifs (ps -axww)."""
    try:
        out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    procs = []
    for line in out.splitlines():
        line = line.strip()
        pid, _, cmd = line.partition(" ")
        cmd = cmd.strip()
        if not cmd or not pid.isdigit():
            continue
        if os.path.basename(cmd.split()[0]) in ("llama-server", "llama-server-rs"):
            procs.append({"pid": int(pid), "command": cmd[:4000]})
    return procs


def harness_scripts_sha256() -> Dict[str, Optional[str]]:
    return {p.name: sha256_file(p) for p in sorted(SCRIPTS_DIR.glob("*.py"))}


def preset_info(env: Mapping[str, str], repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    default = Path(repo_root) / "local_llm_adk" / "configs" / "llama_models_preset.ini"
    p = Path(env.get("LLAMA_MODELS_PRESET") or default)
    return {"path": _rel(p, repo_root), "exists": p.is_file(), "sha256": sha256_file(p),
            "source": "LLAMA_MODELS_PRESET" if env.get("LLAMA_MODELS_PRESET") else "default"}


def collect_provenance(repo_root: Path = REPO_ROOT, *, env: Optional[Mapping[str, str]] = None,
                       probe_version: bool = True, include_processes: bool = True,
                       binary_path: Optional[str] = None, version_timeout: float = VERSION_TIMEOUT_S,
                       neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> Dict[str, Any]:
    """Empreinte complète (git, python, scripts, preset, moteur, env, processus). Ne lève pas d'exception."""
    env = dict(os.environ if env is None else env)
    prov: Dict[str, Any] = {"provenance_version": PROVENANCE_VERSION, "collected_at": now_iso()}
    prov.update(git_state(repo_root, neutral_globs))
    prov["python"] = {"version": platform.python_version(), "implementation": platform.python_implementation(),
                      "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(),
                      "host": platform.node()}
    prov["harness_scripts"] = harness_scripts_sha256()
    prov["preset"] = preset_info(env, repo_root)
    try:
        prov["engine"] = engine_info(env, repo_root, probe_version=probe_version, binary_path=binary_path,
                                     version_timeout=version_timeout)
    except Exception as e:  # pragma: no cover — la provenance ne doit jamais faire échouer un run
        prov["engine"] = {"error": f"{type(e).__name__}: {e}"}
    prov["env"] = _masked_env(env)
    prov["processes"] = llama_processes() if include_processes else None
    return prov


def provenance_changes(old: Optional[Mapping[str, Any]], new: Mapping[str, Any]) -> List[str]:
    """Différences de CODE bloquantes à la reprise d'un run (git_sha, diff_sha256)."""
    if not old:
        return ["provenance absente du run existant (méta antérieure au 2026-10-24)"]
    out = []
    for k in ("git_sha", "diff_sha256"):
        if old.get(k) != new.get(k):
            out.append(f"{k} {str(old.get(k))[:12]} → {str(new.get(k))[:12]}")
    return out


def environment_changes(old: Optional[Mapping[str, Any]], new: Mapping[str, Any]) -> List[str]:
    """Différences non bloquantes (moteur, binaire, preset, env) à tracer dans provenance_history."""
    if not old:
        return []
    out = []
    oe, ne = old.get("engine") or {}, new.get("engine") or {}
    for k in ("name", "sha256"):
        if oe.get(k) != ne.get(k):
            out.append(f"engine.{k} {str(oe.get(k))[:12]} → {str(ne.get(k))[:12]}")
    if (old.get("preset") or {}).get("sha256") != (new.get("preset") or {}).get("sha256"):
        out.append("preset.sha256")
    oenv, nenv = old.get("env") or {}, new.get("env") or {}
    for k in sorted(set(oenv) | set(nenv)):
        if oenv.get(k) != nenv.get(k):
            out.append(f"env.{k} {oenv.get(k)!r} → {nenv.get(k)!r}")
    return out


def compact(prov: Mapping[str, Any]) -> Dict[str, Any]:
    """Résumé court (historique de provenance, journal d'accès holdout)."""
    eng = prov.get("engine") or {}
    return {"collected_at": prov.get("collected_at"), "git_sha": prov.get("git_sha"), "git_dirty": prov.get("git_dirty"),
            "diff_sha256": prov.get("diff_sha256"), "engine": eng.get("name"), "engine_sha256": eng.get("sha256"),
            "env": prov.get("env")}


def _write_rotating(path: Path, data: bytes) -> str:
    """Écrit `data` ; si un fichier différent existe déjà, il est conservé sous <stem>__<sha12><suffix>."""
    sha = sha256_bytes(data)
    if path.exists():
        old = path.read_bytes()
        if old == data:
            return sha
        path.rename(path.with_name(f"{path.stem}__{sha256_bytes(old)[:12]}{path.suffix}"))
    path.write_bytes(data)
    return sha


def write_dirty_artifacts(run_dir: Path, repo_root: Path = REPO_ROOT,
                          neutral_globs: Sequence[str] = NEUTRAL_GLOBS) -> Dict[str, Any]:
    """Écrit code_diff.patch + untracked_files.txt dans `run_dir` ; renvoie leurs sha256 (meta['provenance'])."""
    root = Path(repo_root)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    patch = bytearray(tracked_diff(root, neutral_globs))
    lines = ["# Fichiers non suivis non ignorés (hors chemins neutres) : sha256  taille  chemin [note]"]
    for u in _untracked_entries(root, untracked_files(root, neutral_globs)):
        note = ""
        size = u.get("size") or 0
        if size <= UNTRACKED_PATCH_MAX_BYTES:
            part = _git(root, ["diff", "--no-index", "--binary", "--", "/dev/null", u["path"]], binary=True,
                        ok_codes=(0, 1))
            if part:
                patch += part
            else:
                note = "  [patch impossible]"
        else:
            note = f"  [contenu non inclus : > {UNTRACKED_PATCH_MAX_BYTES // (1024 * 1024)} Mo]"
        lines.append(f"{u.get('sha256') or '-'}  {u.get('size')}  {u['path']}{note}")
    txt = ("\n".join(lines) + "\n").encode("utf-8")
    return {
        "code_diff_patch": {"file": "code_diff.patch", "sha256": _write_rotating(run_dir / "code_diff.patch", bytes(patch)),
                            "bytes": len(patch)},
        "untracked_files_txt": {"file": "untracked_files.txt",
                                "sha256": _write_rotating(run_dir / "untracked_files.txt", txt),
                                "n": len(lines) - 1},
        "written_at": now_iso(),
    }


def summary_lines(prov: Mapping[str, Any], max_files: int = 10) -> List[str]:
    eng = prov.get("engine") or {}
    env = prov.get("env") or {}
    tag = prov.get("nearest_tag")
    state = ("arbre propre" if prov.get("git_dirty") is False else
             "ARBRE SALE" if prov.get("git_dirty") else "état git inconnu")
    lines = [
        f"git {prov.get('git_sha_short')} ({prov.get('branch')}{', tag ' + tag if tag else ''}) · {state}"
        f" · {prov.get('n_dirty_files', 0)} fichier(s) modifié(s), {prov.get('neutral_changes', 0)} neutre(s) ignoré(s)"
        f" · diff_sha256 {str(prov.get('diff_sha256'))[:12]}",
        f"moteur {eng.get('name')} · {eng.get('binary')} · sha256 {str(eng.get('sha256'))[:12]} · "
        f"version {str(eng.get('version') or '?').splitlines()[0][:80]} ({eng.get('version_probe')})",
        "env " + " ".join(f"{k}={env.get(k)}" for k in ENV_KEYS_ALWAYS)
        + f" · preset {str((prov.get('preset') or {}).get('sha256'))[:12]}",
    ]
    procs = prov.get("processes")
    if procs:
        lines.append(f"{len(procs)} processus llama-server actif(s) : " + " | ".join(p["command"][:120] for p in procs[:3]))
    if prov.get("git_dirty"):
        lines += [f"  {f}" for f in (prov.get("dirty_files") or [])[:max_files]]
        if (prov.get("n_dirty_files") or 0) > max_files:
            lines.append(f"  … {prov['n_dirty_files'] - max_files} autre(s)")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="empreinte complète en JSON")
    ap.add_argument("--no-version", action="store_true", help="ne pas exécuter `<binaire> --version`")
    a = ap.parse_args()
    prov = collect_provenance(probe_version=not a.no_version)
    if a.json:
        print(json.dumps(prov, ensure_ascii=False, indent=2, default=str))
    else:
        print("\n".join(summary_lines(prov, max_files=30)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
