"""
Architecture : Anti-Refusal Code-AST Specialist MoA (Topo Hyb 02)
------------------------------------------------------------------
Anti-refusal constructive re-framing + Static AST compiler validation loop + Lead synthesis.
"""

import ast
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from local_llm_adk.architectures.base_architecture import (
    BaseArchitecture,
    ArchitectureOutput,
    query_local_ollama,
    safe_format,
    clean_model_verbiage,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.prompt_checklist import prompt_checklist_from


def extract_code_blocks(text: str) -> str:
    blocks = re.findall(r"```(?:python|py|javascript|js|sql|html|css|cpp|c|sh|bash)?\n(.*?)```", text, flags=re.DOTALL)
    return "\n\n".join(b.strip() for b in blocks) if blocks else text.strip()


def validate_python_ast(code: str) -> Tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError line {e.lineno}: {e.msg}"
    except Exception as e:
        return False, str(e)


class AntiRefusalCodeASTSpecialistMoA(BaseArchitecture):
    """Anti-Refusal Code-AST Specialist MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_hyb_02_antirefusal_code_ast_specialist_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_hyb_02_antirefusal_code_ast_specialist_moa",
        )

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        # Stage 1: Intent Re-Framer (SmolLM2 1.7B)
        reframer_cfg = cfg.get("intent_reframer", {})
        r_res = query_local_ollama(
            model=reframer_cfg.get("model", "smollm2:1.7b"),
            prompt=safe_format(reframer_cfg.get("prompt_template", "Request: {prompt}\nSpec:"), prompt=prompt),
            temp=0.1,
            max_tokens=200,
        )
        spec = r_res.get("response", prompt).strip()

        # Stage 2: Coder Drafter (Qwen 2.5 Coder)
        coder_cfg = cfg.get("coder_drafter", {})
        c_res = query_local_ollama(
            model=coder_cfg.get("model", "qwen2.5:0.5b"),
            prompt=safe_format(coder_cfg.get("prompt_template", "Spec: {spec}\nCode:"), spec=spec),
            temp=0.1,
            max_tokens=500,
        )
        code_draft = c_res.get("response", "")
        code_body = extract_code_blocks(code_draft)

        # Stage 3: AST Verification & Repair
        is_valid = True
        repaired = False
        if "def " in code_body or "class " in code_body or "python" in prompt.lower():
            is_valid, err = validate_python_ast(code_body)
            if not is_valid:
                rep_cfg = cfg.get("ast_repairer", {})
                rep_res = query_local_ollama(
                    model=rep_cfg.get("model", "deepseek-r1:1.5b"),
                    prompt=safe_format(rep_cfg.get("prompt_template", "Error: {error}\nCode:\n{code}"), error=err, code=code_body),
                    temp=0.1,
                    max_tokens=400,
                )
                clean_rep = sanitize_thinking_output(rep_res.get("response", ""))["clean_text"]
                rep_code = extract_code_blocks(clean_rep)
                if validate_python_ast(rep_code)[0]:
                    code_body = rep_code
                    repaired = True
                    is_valid = True

        # Stage 4: Lead Architect Synthesizer (Gemma 3n)
        synth_cfg = cfg.get("lead_architect_synthesizer", {})
        s_res = query_local_ollama(
            model=synth_cfg.get("model", "gemma3n:latest"),
            prompt=safe_format(
                synth_cfg.get("prompt_template", "Task: {prompt}\nCode:\n{code}"),
                prompt=prompt,
                code=code_body,
            ),
            temp=0.15,
            max_tokens=800,
        )
        final_text = clean_model_verbiage(s_res.get("response", ""))

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 90.0

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            synthesized_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=2 if repaired else 1,
            final_score=min(100.0, completeness * 0.9 + 10.0),
            completeness_rate=completeness,
            hallucination_rate=0.0 if is_valid else 5.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
            metadata={"ast_validated": is_valid, "repaired": repaired},
        )
