#!/usr/bin/env python3
"""Régénère rust_llama_server/src/uspace_terms.rs depuis les listes Python (source de vérité)."""
import ast
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
REPO = HERE.parent


def main() -> None:
    src = (REPO / "local_llm_adk/inference/uspace_signals.py").read_text(encoding="utf-8")
    gate = (REPO / "local_llm_adk/architectures/uspace_gate.py").read_text(encoding="utf-8")
    terms = cats = cues = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "USPACE_TERMS":
                terms = ast.literal_eval(node.value)
            elif node.target.id == "USPACE_CATEGORIES":
                cats = ast.literal_eval(node.value)
    for node in ast.parse(gate).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "MISSING_INFO_CUES":
            cues = ast.literal_eval(node.value)
    assert terms and cats and cues

    def rs_str(s: str) -> str:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    out = [
        "//! Listes générées automatiquement depuis `local_llm_adk/inference/uspace_signals.py` et",
        "//! `local_llm_adk/architectures/uspace_gate.py` (source de vérité Python, lexique officiel",
        "//! s2labres/U-Space `data/uspace_terms.yaml`). Ne pas éditer à la main : régénérer avec",
        "//! `scripts/gen_uspace_terms.py`.",
        "",
        "pub(crate) const USPACE_CATEGORIES: [&str; 4] = [" + ", ".join(rs_str(c) for c in cats) + "];",
        "",
    ]
    for c in cats:
        for kind in ("anchors", "poles"):
            words = terms[c][kind]
            out.append(f"pub(crate) const {kind.upper()}_{c.upper()}: [&str; {len(words)}] = [")
            line = "    "
            for w in words:
                tok = rs_str(w) + ", "
                if len(line) + len(tok) > 110:
                    out.append(line.rstrip())
                    line = "    "
                line += tok
            out.append(line.rstrip())
            out.append("];")
            out.append("")
    out.append("/// (anchors, poles) par catégorie, dans l'ordre de `USPACE_CATEGORIES`.")
    out.append("pub(crate) fn terms_for(cat: usize) -> (&'static [&'static str], &'static [&'static str]) {")
    out.append("    match cat {")
    for ci, c in enumerate(cats):
        out.append(f"        {ci} => (&ANCHORS_{c.upper()}, &POLES_{c.upper()}),")
    out.append("        _ => (&[], &[]),")
    out.append("    }")
    out.append("}")
    out.append("")
    out.append(f"pub(crate) const MISSING_INFO_CUES: [&str; {len(cues)}] = [")
    out.extend("    " + rs_str(cue) + "," for cue in cues)
    out.append("];")
    target = HERE / "src" / "uspace_terms.rs"
    target.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{target}: {len(cats)} categories, {sum(len(terms[c][k]) for c in cats for k in ('anchors', 'poles'))} terms, {len(cues)} cues")


if __name__ == "__main__":
    main()
