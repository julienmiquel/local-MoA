"""
Intégrité (Prompt 2.1) : comparer les clés de tenseurs d'une variante (modèle « abliterated », fusion LoRA) avec sa
base avant tout benchmark. Cas connu sur Gemma 4 E2B : cinq variantes sur treize omettaient 60 tenseurs des couches à
KV partagé, les outils d'export ignorant cette architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass
class IntegrityReport:
    base_count: int
    variant_count: int
    missing_in_variant: List[str] = field(default_factory=list)
    extra_in_variant: List[str] = field(default_factory=list)
    shape_mismatch: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing_in_variant and not self.shape_mismatch

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "base_count": self.base_count,
            "variant_count": self.variant_count,
            "missing_in_variant": list(self.missing_in_variant),
            "extra_in_variant": list(self.extra_in_variant),
            "shape_mismatch": list(self.shape_mismatch),
        }


def compare_tensor_tables(base: Dict[str, Sequence[int]], variant: Dict[str, Sequence[int]]) -> IntegrityReport:
    """Compare deux tables {nom: forme}. Échoue (`ok = False`) si des clés manquent ou si une forme diffère."""
    missing = sorted(k for k in base if k not in variant)
    extra = sorted(k for k in variant if k not in base)
    mism = sorted(k for k in base if k in variant and tuple(int(x) for x in base[k]) != tuple(int(x) for x in variant[k]))
    return IntegrityReport(base_count=len(base), variant_count=len(variant), missing_in_variant=missing, extra_in_variant=extra, shape_mismatch=mism)


def gguf_tensor_table(path: str) -> Dict[str, List[int]]:
    """{nom: forme GGUF (ne)} d'un fichier GGUF, via gguf-py (lecture mmap de l'en-tête)."""
    from local_llm_adk.refusal.directions import _import_gguf

    gguf = _import_gguf()
    reader = gguf.GGUFReader(path)
    return {t.name: [int(x) for x in t.shape] for t in reader.tensors}


def check_gguf_integrity(base_path: str, variant_path: str) -> IntegrityReport:
    return compare_tensor_tables(gguf_tensor_table(base_path), gguf_tensor_table(variant_path))
