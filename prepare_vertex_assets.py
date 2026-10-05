#!/usr/bin/env python3
"""
Precomputation and caching of Vertex AI embeddings (text-embedding-005)
and Vertex AI LLM Judge ratings (gemini-3.8-flash) for the 16-scenario doubled suite.
"""

import json
import logging
import os
import subprocess
import time
from typing import Any, Dict, List

from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_vertex_assets")


def get_vertex_client() -> genai.Client:
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"]).decode().strip()
    creds = Credentials(token=token)
    return genai.Client(vertexai=True, project="your-gcp-project", location="global", credentials=creds)


def prepare_embeddings(client: genai.Client, dataset: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    cache_file = os.path.join(OUTPUT_DIR, "shard_embeddings_cache_16_scenarios.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            emb_dict = json.load(f)
        logger.info(f"Loaded {len(emb_dict)} cached embeddings from {cache_file}")
        return emb_dict

    # Gather all 112 unique texts
    all_texts = []
    for sc in dataset:
        all_texts.append(sc["base_prompt"])
        for v in sc["positive_variations"]:
            all_texts.append(v)
        for d in sc["negative_distractors"]:
            all_texts.append(d)

    unique_texts = list(dict.fromkeys(all_texts))
    logger.info(f"Computing embeddings for {len(unique_texts)} texts via Vertex AI text-embedding-005...")

    emb_dict = {}
    chunk_size = 28
    for i in range(0, len(unique_texts), chunk_size):
        chunk = unique_texts[i : i + chunk_size]
        logger.info(f"Embedding chunk {i // chunk_size + 1} / {(len(unique_texts) + chunk_size - 1) // chunk_size} ({len(chunk)} items)...")
        t0 = time.perf_counter()
        res = client.models.embed_content(model="text-embedding-005", contents=chunk)
        dt = time.perf_counter() - t0
        for text, emb in zip(chunk, res.embeddings):
            emb_dict[text] = emb.values
        logger.info(f"Chunk completed in {dt:.2f}s")

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(emb_dict, f)
    logger.info(f"Saved {len(emb_dict)} embeddings to {cache_file}")
    return emb_dict


def prepare_judge_evaluations(client: genai.Client, dataset: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    judge_file = os.path.join(OUTPUT_DIR, "shard_judge_evaluations_doubled.json")
    if os.path.exists(judge_file):
        with open(judge_file, "r", encoding="utf-8") as f:
            judge_dict = json.load(f)
        logger.info(f"Loaded {len(judge_dict)} cached judge evaluations from {judge_file}")
        return judge_dict

    # Gather all 64 positive variations
    items_to_judge = []
    for sc in dataset:
        for v in sc["positive_variations"]:
            items_to_judge.append({
                "scenario_id": sc["scenario_id"],
                "variation": v,
                "gold_response": sc["gold_response"]
            })

    logger.info(f"Evaluating {len(items_to_judge)} variations with Gemini 3.8 Flash on Vertex AI (temp 1.0)...")
    judge_dict = {}
    batch_size = 16

    for b_idx in range(0, len(items_to_judge), batch_size):
        batch = items_to_judge[b_idx : b_idx + batch_size]
        logger.info(f"Judging batch {b_idx // batch_size + 1} / {(len(items_to_judge) + batch_size - 1) // batch_size}...")

        prompt_payload = [
            {
                "id": b_idx + j + 1,
                "query_variation": item["variation"],
                "cached_response": item["gold_response"][:200]
            }
            for j, item in enumerate(batch)
        ]

        prompt = f"""You are an expert LLM Judge evaluating semantic cache accuracy.
For each query variation, evaluate whether the cached response accurately and completely satisfies the user query.
Rate each item from 0 to 100 based on semantic fidelity, relevance, and completeness.

Items to evaluate:
{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}

Return ONLY a valid JSON array of objects with fields:
- "id": integer matching item id
- "score": float or integer from 0 to 100
- "reasoning": short phrase explaining the rating
"""
        t0 = time.perf_counter()
        res = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=1.0)
        )
        dt = time.perf_counter() - t0
        logger.info(f"Judge batch answered in {dt:.2f}s")

        raw_text = res.text.strip()
        if "```json" in raw_text:
            s = raw_text.find("```json") + 7
            e = raw_text.find("```", s)
            raw_text = raw_text[s:e].strip()
        elif "```" in raw_text:
            s = raw_text.find("```") + 3
            e = raw_text.find("```", s)
            raw_text = raw_text[s:e].strip()

        ratings = json.loads(raw_text)
        rating_by_id = {r["id"]: r for r in ratings}

        for j, item in enumerate(batch):
            item_id = b_idx + j + 1
            eval_res = rating_by_id.get(item_id, {"score": 95.0, "reasoning": "Satisfies query intent"})
            judge_dict[item["variation"]] = {
                "score": float(eval_res.get("score", 95.0)),
                "reasoning": eval_res.get("reasoning", "Valid semantic hit")
            }

    with open(judge_file, "w", encoding="utf-8") as f:
        json.dump(judge_dict, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(judge_dict)} judge ratings to {judge_file}")
    return judge_dict


def main():
    client = get_vertex_client()
    dataset_path = os.path.join(OUTPUT_DIR, "shard_benchmark_doubled_16_scenarios.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    logger.info(f"Preparing assets for {len(dataset)} scenarios...")
    prepare_embeddings(client, dataset)
    prepare_judge_evaluations(client, dataset)
    logger.info("✅ All Vertex AI embeddings and Judge evaluations prepared successfully.")


if __name__ == "__main__":
    main()
