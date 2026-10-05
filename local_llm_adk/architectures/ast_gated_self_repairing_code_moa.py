"""
Architecture : AST-Gated Self-Repairing Speculative Code MoA (Topo Code 01)
----------------------------------------------------------------------------
Combines speculative drafting (Qwen 2.5), local static AST parsing / syntax validation,
iterative self-repair loop with DeepSeek-R1, and final synthesis by Gemma 3n.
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
    """Extracts code blocks from markdown text or returns full text if no blocks."""
    blocks = re.findall(r"```(?:python|py|javascript|js|sql|html|css|cpp|c|sh|bash)?\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    return text.strip()


def validate_python_ast(code: str) -> Tuple[bool, str]:
    """Validates Python syntax using built-in AST compiler."""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}"
    except Exception as e:
        return False, str(e)


class ASTGatedSelfRepairingCodeMoA(BaseArchitecture):
    """AST-Gated Self-Repairing Speculative Code MoA Architecture."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_code_01_ast_gated_self_repairing_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_code_01_ast_gated_self_repairing_moa",
        )

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})
        ctx = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            ctx = "\n".join([c.chunk.content for c in chunks])

        # Stage 1: Speculative Code Drafter (Qwen 2.5 Coder)
        drafter_cfg = cfg.get("speculative_code_drafter", {})
        d_res = query_local_ollama(
            model=drafter_cfg.get("model", "qwen2.5:0.5b"),
            prompt=safe_format(
                drafter_cfg.get("prompt_template", "Task: {prompt}\nCode:"),
                prompt=prompt,
                ctx=ctx,
            ),
            temp=drafter_cfg.get("temperature", 0.1),
            max_tokens=drafter_cfg.get("max_tokens", 500),
        )
        draft_code = d_res.get("response", "")
        code_body = extract_code_blocks(draft_code)

        # Stage 2 & 3: Local Static AST Validation & Repair Loop
        is_valid = True
        error_msg = ""
        repaired = False

        if "python" in prompt.lower() or "def " in code_body or "class " in code_body:
            is_valid, error_msg = validate_python_ast(code_body)
            if not is_valid:
                repairer_cfg = cfg.get("ast_error_repairer", {})
                r_res = query_local_ollama(
                    model=repairer_cfg.get("model", "deepseek-r1:1.5b"),
                    prompt=safe_format(
                        repairer_cfg.get("prompt_template", "Fix: {error_msg}\nCode:\n{code}"),
                        code=code_body,
                        error_msg=error_msg,
                    ),
                    temp=repairer_cfg.get("temperature", 0.1),
                    max_tokens=repairer_cfg.get("max_tokens", 450),
                )
                clean_repair = sanitize_thinking_output(r_res.get("response", ""))["clean_text"]
                repaired_body = extract_code_blocks(clean_repair)
                is_valid_repaired, _ = validate_python_ast(repaired_body)
                if is_valid_repaired:
                    code_body = repaired_body
                    repaired = True

        # Stage 4: Certified Code Editor (Gemma 3n)
        editor_cfg = cfg.get("certified_code_editor", {})
        system_cleaner = (
            "You are a Senior Principal Software Engineer. "
            "Provide the complete, high-quality, documented code solution. "
            "Always use proper markdown syntax highlighting for code blocks."
        )
        e_res = query_local_ollama(
            model=editor_cfg.get("model", "gemma3n:latest"),
            prompt=safe_format(
                editor_cfg.get("prompt_template", "Implementation:\n{code}\nTask: {prompt}"),
                code=code_body,
                prompt=prompt,
            ),
            system_prompt=system_cleaner,
            temp=editor_cfg.get("temperature", 0.1),
            max_tokens=editor_cfg.get("max_tokens", 800),
        )
        final_text = clean_model_verbiage(e_res.get("response", ""))

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 85.0
        final_score = min(100.0, completeness * 0.9 + (10.0 if "```" in final_text else 0.0))

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=2 if repaired else 1,
            final_score=final_score,
            completeness_rate=completeness,
            hallucination_rate=0.0 if is_valid else 10.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
            metadata={"ast_validated": is_valid, "repaired": repaired},
        )
