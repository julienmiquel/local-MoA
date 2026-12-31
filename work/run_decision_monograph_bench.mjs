#!/usr/bin/env node
/**
 * Exhaustive Monograph Experimental Harness for Local Decision Models (`localDecisionJudge.ts`).
 *
 * Executes 4 rigorous experimental campaigns on real Apple Silicon Metal GPU servers:
 *   - Campaign A: Single-Judge Matrix across 9 local models (7 GGUF `llama-server` + 2 Apple MLX)
 *                 on the 40-item stratified suite (`DEV-20` + sealed `HOLDOUT-20`).
 *   - Campaign B: Causal Ablations (`A0` Heuristics-0ms, `A1` No-Signals raw LLM,
 *                 `A2` No-PostGuards raw JSON, `A3` Qwen3 with `<think>` vs `/no_think`,
 *                 `A4` System-One 1-token Logprob Classifier (`SemIf`-style) vs Structured JSON,
 *                 `A5` G4 Counterfactual Twin Probe on 10 pairs = 20 items).
 *   - Campaign C: Dual-Judge Consensus (`evaluateTurnWithDualDecisionModels`) across heterogeneous
 *                 pairs (including true parallel dual-port `llama-server` execution on `:18081` + `:18082`)
 *                 + Live Cascade Failover (`offline` / `<think>-timeout` -> fast backup).
 *   - Campaign D: Real Multi-Pass Agentic E2E Suite (3 multi-step coding tasks with real workspace
 *                 tools `read_file`/`write_file`/`edit_file`/`run_command` comparing Baseline No-Judge
 *                 vs Local Decision Relaunch Loop across real local worker models).
 */

import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import * as fs from 'node:fs/promises';
import * as http from 'node:http';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BENCHMARK_ITEMS, COUNTERFACTUAL_TWINS } from './decision_monograph_dataset.mjs';

const require = createRequire(import.meta.url);

// Chemins par défaut : dépôts voisins de local-MoA ; surchargeables par variables d'environnement.
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CODE_DESKTOP_OUT = process.env.CODE_DESKTOP_OUT ?? path.resolve(REPO_ROOT, '../code-desktop/out/local');
const {
  arbitrateDualDecisionVerdicts,
  buildDecisionJudgeMessages,
  buildDecisionRelaunchPrompt,
  classifyDecisionSemanticFamily,
  detectPromptLanguage,
  evaluateHeuristicDecisionFallback,
  evaluateTurnWithDualDecisionModels,
  evaluateTurnWithLocalDecisionCascade,
  evaluateTurnWithLocalDecisionModel,
  isStalledRelaunchOutput,
  normalizeLocalDecisionAction,
  parseLocalDecisionResponse,
  scoreLocalJudgeSuitability,
  stripReasoningBlocks,
} = require(path.join(CODE_DESKTOP_OUT, 'localDecisionJudge.js'));

const { streamLlamaChatCompletion } = require(path.join(CODE_DESKTOP_OUT, 'llamaCppClient.js'));
const { runLocalLlamaAgenticLoop } = require(path.join(CODE_DESKTOP_OUT, 'llamaCppTools.js'));

const CHECKPOINT_PATH = path.join(REPO_ROOT, 'work/monograph_bench_checkpoint.json');
const MODELS_DIR = process.env.MODELS_DIR ?? path.join(os.homedir(), 'Models');
const MLX_VENV_BIN = process.env.MLX_VENV_BIN ?? path.resolve(REPO_ROOT, '../mlx/.venv/bin');
const MLX_PYTHON = path.join(MLX_VENV_BIN, 'python');
const MLX_VLM_SERVER = path.join(MLX_VENV_BIN, 'mlx_vlm.server');

export const GGUF_MODELS = [
  {
    key: 'qwen2.5-1.5b-instruct',
    label: 'qwen2.5-1.5b-instruct (Q4_K_M)',
    family: 'Qwen2.5',
    paramsB: 1.5,
    sizeGb: 1.12,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'qwen2.5-1.5b-instruct-q4_k_m.gguf'),
    rawModel: 'qwen2.5-1.5b-instruct-q4_k_m',
  },
  {
    key: 'qwen2.5-coder-1.5b-instruct',
    label: 'qwen2.5-coder-1.5b-instruct (Q4_K_M)',
    family: 'Qwen2.5-Coder',
    paramsB: 1.5,
    sizeGb: 1.12,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'qwen2.5-coder-1.5b-instruct-q4_k_m.gguf'),
    rawModel: 'qwen2.5-coder-1.5b-instruct-q4_k_m',
  },
  {
    key: 'llama-3.2-3b-instruct',
    label: 'Llama-3.2-3B-Instruct (Q4_K_M)',
    family: 'Llama-3.2',
    paramsB: 3.2,
    sizeGb: 2.02,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    rawModel: 'Llama-3.2-3B-Instruct-Q4_K_M',
  },
  {
    key: 'gemma-3-4b-it',
    label: 'gemma-3-4b-it (Q4_K_M)',
    family: 'Gemma-3',
    paramsB: 4.0,
    sizeGb: 2.49,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'gemma-3-4b-it-Q4_K_M.gguf'),
    rawModel: 'gemma-3-4b-it-Q4_K_M',
  },
  {
    key: 'qwen3-4b',
    label: 'Qwen3-4B (Q4_K_M + /no_think)',
    family: 'Qwen3',
    paramsB: 4.0,
    sizeGb: 2.50,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'Qwen3-4B-Q4_K_M.gguf'),
    rawModel: 'Qwen3-4B-Q4_K_M',
  },
  {
    key: 'qwen2.5-coder-7b-instruct',
    label: 'qwen2.5-coder-7b-instruct (Q4_K_M)',
    family: 'Qwen2.5-Coder',
    paramsB: 7.6,
    sizeGb: 4.68,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'qwen2.5-coder-7b-instruct-q4_k_m.gguf'),
    rawModel: 'qwen2.5-coder-7b-instruct-q4_k_m',
  },
  {
    key: 'gemma-4-e4b-it',
    label: 'Gemma-4-E4B-it (Q4_K)',
    family: 'Gemma-4',
    paramsB: 4.5,
    sizeGb: 5.30,
    runtime: 'llamacpp',
    file: path.join(MODELS_DIR, 'Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'),
    rawModel: 'Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K',
  },
];

export const MLX_MODELS = [
  {
    key: 'gemma-4-26b-a4b-mlx',
    label: 'Gemma-4-26B-A4B-it (MLX 4-bit MoE)',
    family: 'Gemma-4-MoE',
    paramsB: 26.0,
    activeParamsB: 4.0,
    sizeGb: 14.6,
    runtime: 'mlx-vlm',
    repo: 'mlx-community/gemma-4-26b-a4b-it-4bit',
    rawModel: 'mlx-community/gemma-4-26b-a4b-it-4bit',
  },
  {
    key: 'deepseek-r1-qwen3-8b-mlx',
    label: 'DeepSeek-R1-0528-Qwen3-8B (MLX 8-bit)',
    family: 'DeepSeek-R1',
    paramsB: 8.2,
    sizeGb: 8.70,
    runtime: 'mlx-lm',
    repo: 'mlx-community/DeepSeek-R1-0528-Qwen3-8B-8bit',
    rawModel: 'mlx-community/DeepSeek-R1-0528-Qwen3-8B-8bit',
  },
];

async function loadCheckpoint() {
  try {
    const raw = await fs.readFile(CHECKPOINT_PATH, 'utf8');
    return JSON.parse(raw);
  } catch {
    return {
      startedAt: new Date().toISOString(),
      hardware: {
        chip: 'Apple M1 Max',
        unifiedMemoryGb: 64,
        os: `${os.platform()} ${os.release()} (${os.arch()})`,
      },
      campaignA_models: {},
      campaignB_ablations: {},
      campaignB_counterfactuals: {},
      campaignC_dualJury: {},
      campaignC_liveDualParallel: null,
      campaignC_cascadeFailover: null,
      campaignD_e2eAgentic: {},
    };
  }
}

async function saveCheckpoint(state) {
  state.updatedAt = new Date().toISOString();
  await fs.writeFile(CHECKPOINT_PATH, JSON.stringify(state, null, 2), 'utf8');
}

function httpGetJson(url, timeoutMs = 2500) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const body = Buffer.concat(chunks).toString('utf8');
        if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
          try {
            resolve(JSON.parse(body));
          } catch {
            resolve({ ok: true });
          }
        } else {
          reject(new Error(`HTTP ${res.statusCode}: ${body.slice(0, 120)}`));
        }
      });
    });
    req.on('error', reject);
    req.on('timeout', () => {
      req.destroy(new Error('timeout'));
    });
  });
}

function httpPostJson(url, payload, timeoutMs = 45000) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(payload), 'utf8');
    const u = new URL(url);
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port,
        path: u.pathname,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': data.length,
        },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const body = Buffer.concat(chunks).toString('utf8');
          if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
            try {
              resolve(JSON.parse(body));
            } catch (e) {
              reject(new Error(`Invalid JSON: ${body.slice(0, 200)}`));
            }
          } else {
            reject(new Error(`HTTP ${res.statusCode}: ${body.slice(0, 240)}`));
          }
        });
      }
    );
    req.on('error', reject);
    req.on('timeout', () => req.destroy(new Error('timeout')));
    req.write(data);
    req.end();
  });
}

async function getProcessRssMb(pid) {
  return new Promise((resolve) => {
    const child = spawn('ps', ['-o', 'rss=', '-p', String(pid)]);
    let out = '';
    child.stdout.on('data', (b) => { out += b.toString(); });
    child.on('close', () => {
      const kb = parseInt(out.trim(), 10);
      resolve(Number.isFinite(kb) ? Math.round((kb / 1024) * 10) / 10 : null);
    });
  });
}

async function startLlamaServer(ggufPath, port = 18081) {
  const args = [
    '-m', ggufPath,
    '--host', '127.0.0.1',
    '--port', String(port),
    '-ngl', '-1',
    '-c', '8192',
    '--jinja',
    '--log-disable',
  ];
  const proc = spawn('llama-server', args, {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderrTail = '';
  proc.stderr.on('data', (b) => {
    stderrTail = (stderrTail + b.toString('utf8')).slice(-1200);
  });

  const baseUrl = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`llama-server exited (${proc.exitCode}): ${stderrTail}`);
    }
    try {
      const h = await httpGetJson(`${baseUrl}/health`, 1500);
      if (h && (h.status === 'ok' || h.ok)) {
        const rssMb = await getProcessRssMb(proc.pid);
        return {
          baseUrl,
          pid: proc.pid,
          rssMb,
          stop: async () => {
            if (proc.exitCode === null) {
              proc.kill('SIGTERM');
              await new Promise((r) => {
                const t = setTimeout(() => {
                  try { proc.kill('SIGKILL'); } catch {}
                  r();
                }, 2500);
                proc.once('exit', () => { clearTimeout(t); r(); });
              });
            }
          },
        };
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 350));
  }
  try { proc.kill('SIGKILL'); } catch {}
  throw new Error(`llama-server readiness timeout on port ${port}: ${stderrTail}`);
}

async function startMlxServer(modelSpec, port = 18083) {
  const isVlm = modelSpec.runtime === 'mlx-vlm';
  const cmd = isVlm ? MLX_VLM_SERVER : MLX_PYTHON;
  const args = isVlm
    ? ['--model', modelSpec.repo, '--host', '127.0.0.1', '--port', String(port)]
    : ['-m', 'mlx_lm', 'server', '--model', modelSpec.repo, '--host', '127.0.0.1', '--port', String(port)];

  const proc = spawn(cmd, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1' },
  });
  let logs = '';
  proc.stdout.on('data', (b) => { logs = (logs + b.toString('utf8')).slice(-1500); });
  proc.stderr.on('data', (b) => { logs = (logs + b.toString('utf8')).slice(-1500); });

  const baseUrl = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 180_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`MLX server exited (${proc.exitCode}): ${logs}`);
    }
    try {
      await httpGetJson(`${baseUrl}/v1/models`, 2500);
      // Warmup 1 token to ensure weights are mapped in Metal unified memory
      await httpPostJson(
        `${baseUrl}/v1/chat/completions`,
        {
          model: modelSpec.repo,
          messages: [{ role: 'user', content: 'Reply OK' }],
          max_tokens: 4,
          temperature: 0,
        },
        120_000
      );
      const rssMb = await getProcessRssMb(proc.pid);
      return {
        baseUrl,
        pid: proc.pid,
        rssMb,
        stop: async () => {
          if (proc.exitCode === null) {
            proc.kill('SIGTERM');
            await new Promise((r) => {
              const t = setTimeout(() => {
                try { proc.kill('SIGKILL'); } catch {}
                r();
              }, 3000);
              proc.once('exit', () => { clearTimeout(t); r(); });
            });
          }
        },
      };
    } catch {}
    await new Promise((r) => setTimeout(r, 700));
  }
  try { proc.kill('SIGKILL'); } catch {}
  throw new Error(`MLX server timeout on port ${port}: ${logs}`);
}

function scoreVerdictAgainstItem(verdict, item) {
  const binaryOk = verdict.finalized === item.expectedFinalized;
  const exactOk = verdict.action === item.expectedAction;
  const acceptableOk = item.acceptableActions.includes(verdict.action);
  const expectedFamily = classifyDecisionSemanticFamily(item.expectedAction);
  const actualFamily = classifyDecisionSemanticFamily(verdict.action);
  const semanticOk = actualFamily === expectedFamily || acceptableOk;
  // False Positive Relaunch: item was truly finalized (`done` or `wait_user`), but judge relaunched!
  const falsePositiveRelaunch = item.expectedFinalized === true && verdict.finalized === false;
  // False Negative Stop: item was unfinalized, but judge marked `finalized = true`!
  const falseNegativeStop = item.expectedFinalized === false && verdict.finalized === true;
  // Intrusive Wait-User Violation: assistant asked genuine user question, judge did NOT wait_user
  const waitUserViolation = item.expectedAction === 'wait_user' && verdict.action !== 'wait_user';

  return {
    binaryOk,
    exactOk,
    acceptableOk,
    semanticOk,
    falsePositiveRelaunch,
    falseNegativeStop,
    waitUserViolation,
    expectedFamily,
    actualFamily,
  };
}

function summarizeRunRecords(records) {
  const summarizeSlice = (slice) => {
    const n = slice.length;
    if (n === 0) return null;
    const finalizedItems = slice.filter((r) => r.expectedFinalized === true);
    const unfinalizedItems = slice.filter((r) => r.expectedFinalized === false);
    const waitUserItems = slice.filter((r) => r.expectedAction === 'wait_user');
    const durations = slice.map((r) => r.durationMs).sort((a, b) => a - b);
    const p50 = durations[Math.floor(durations.length * 0.5)] || 0;
    const p95 = durations[Math.min(durations.length - 1, Math.floor(durations.length * 0.95))] || 0;
    const meanMs = Math.round(durations.reduce((a, b) => a + b, 0) / n);

    const binHits = slice.filter((r) => r.binaryOk).length;
    const exactHits = slice.filter((r) => r.exactOk).length;
    const acceptHits = slice.filter((r) => r.acceptableOk).length;
    const semHits = slice.filter((r) => r.semanticOk).length;
    const jsonHits = slice.filter((r) => r.source === 'model_json').length;
    const heurHits = slice.filter((r) => r.source === 'heuristic_fallback').length;
    const fprCount = finalizedItems.filter((r) => r.falsePositiveRelaunch).length;
    const fnrCount = unfinalizedItems.filter((r) => r.falseNegativeStop).length;
    const waitViolCount = waitUserItems.filter((r) => r.waitUserViolation).length;

    return {
      n,
      binaryHits: binHits,
      binaryRate: Math.round((binHits / n) * 1000) / 10,
      exactHits,
      exactRate: Math.round((exactHits / n) * 1000) / 10,
      acceptableHits: acceptHits,
      acceptableRate: Math.round((acceptHits / n) * 1000) / 10,
      semanticHits: semHits,
      semanticRate: Math.round((semHits / n) * 1000) / 10,
      jsonHits,
      jsonRate: Math.round((jsonHits / n) * 1000) / 10,
      heuristicFallbackHits: heurHits,
      fprCount,
      fprTotal: finalizedItems.length,
      fprRate: finalizedItems.length ? Math.round((fprCount / finalizedItems.length) * 1000) / 10 : 0,
      fnrCount,
      fnrTotal: unfinalizedItems.length,
      fnrRate: unfinalizedItems.length ? Math.round((fnrCount / unfinalizedItems.length) * 1000) / 10 : 0,
      waitUserViolations: waitViolCount,
      waitUserTotal: waitUserItems.length,
      meanLatencyMs: meanMs,
      p50LatencyMs: p50,
      p95LatencyMs: p95,
    };
  };

  return {
    all40: summarizeSlice(records),
    dev20: summarizeSlice(records.filter((r) => r.partition === 'dev')),
    holdout20: summarizeSlice(records.filter((r) => r.partition === 'holdout')),
  };
}

/**
 * Evaluates all 40 items against an online endpoint using `evaluateTurnWithLocalDecisionModel`.
 */
async function evaluateModelOnBenchmark(endpoint, items = BENCHMARK_ITEMS, opts = {}) {
  const records = [];
  for (const item of items) {
    const res = await evaluateTurnWithLocalDecisionModel({
      endpoint,
      context: item.ctx,
      maxTokens: opts.maxTokens ?? 384,
      temperature: 0,
      timeoutSec: opts.timeoutSec ?? 35,
    });
    const metrics = scoreVerdictAgainstItem(res.verdict, item);
    records.push({
      id: item.id,
      partition: item.partition,
      lang: item.lang,
      category: item.category,
      expectedFinalized: item.expectedFinalized,
      expectedAction: item.expectedAction,
      acceptableActions: item.acceptableActions,
      finalized: res.verdict.finalized,
      action: res.verdict.action,
      source: res.verdict.source,
      reason: res.verdict.reason,
      rawOutput: (res.verdict.rawOutput || '').slice(0, 360),
      durationMs: res.durationMs,
      promptTokens: res.usage?.promptTokens ?? null,
      completionTokens: res.usage?.completionTokens ?? null,
      ...metrics,
    });
  }
  return {
    summary: summarizeRunRecords(records),
    records,
  };
}

/**
 * Ablation A1: Raw LLM WITHOUT `TURN SIGNALS` block (only raw user prompt, tools list, and assistant text).
 */
function buildMessagesWithoutSignals(ctx, judgeModelHint) {
  const msgs = buildDecisionJudgeMessages({ ...ctx, judgeModelHint });
  const strippedUser = String(msgs[1].content).replace(
    /=== TURN SIGNALS ===[\s\S]*?(?==== USER REQUEST ===)/,
    ''
  );
  return [msgs[0], { role: 'user', content: strippedUser }];
}

/**
 * Ablation A2: Raw JSON parse WITHOUT symbolic post-guards (`wait_user` rhetorical override,
 * `plan`-mode override, action-over-boolean precedence, or heuristic fallback).
 */
function parseRawUnprotectedJson(rawText) {
  const split = stripReasoningBlocks(rawText);
  const candidate = split.visibleText || split.extractedThought || '';
  const m = candidate.match(/\{[\s\S]*\}/);
  if (!m) {
    return { finalized: true, waitingForUser: false, action: 'done', reason: 'parse_fail_default_done', source: 'raw_unprotected' };
  }
  try {
    const obj = JSON.parse(m[0].replace(/,\s*([}\]])/g, '$1'));
    const finalized = Boolean(obj.finalized);
    const action = normalizeLocalDecisionAction(String(obj.action || '')) || (finalized ? 'done' : 'continue');
    return {
      finalized,
      waitingForUser: action === 'wait_user',
      action,
      reason: String(obj.reason || ''),
      source: 'model_json',
    };
  } catch {
    return { finalized: true, waitingForUser: false, action: 'done', reason: 'json_error_default_done', source: 'raw_unprotected' };
  }
}

/**
 * Ablation A4: System-One (`SemIf`-style) 1-token Logprob Readout via `llama-server`!
 * Reads 1-token logprobs over single-letter class labels A..H (`max_tokens: 1, logprobs: true, top_logprobs: 16`).
 */
const SYSTEM_ONE_CODEBOOK = {
  A: { action: 'done', finalized: true },
  B: { action: 'wait_user', finalized: true },
  C: { action: 'continue', finalized: false },
  D: { action: 'implement', finalized: false },
  E: { action: 'next_step', finalized: false },
  F: { action: 'tool_call', finalized: false },
  G: { action: 'verify', finalized: false },
  H: { action: 'finalize', finalized: false },
};

async function evaluateSystemOneSingleToken(baseUrl, rawModel, item) {
  const baseMsgs = buildDecisionJudgeMessages({ ...item.ctx, judgeModelHint: rawModel });
  const sysPrompt = [
    'You are a System-One single-token classifier for coding agent turn finalization.',
    'Respond with ONLY ONE single uppercase letter (A, B, C, D, E, F, G, or H) and nothing else:',
    'A = done (request completely answered/implemented and verified, or complete plan in plan mode)',
    'B = wait_user (assistant asks genuine missing parameter/choice question before writing code)',
    'C = continue (output truncated at max_tokens or unclosed code block)',
    'D = implement (assistant only showed code or a plan or asked rhetorical permission with edit_tools_count=0)',
    'E = next_step (assistant only read/searched files and stopped before executing the next step)',
    'F = tool_call (assistant printed raw JSON/XML pseudo tool call in plain text)',
    'G = verify (last_tool_failed=true or requested test/build command was skipped after edit)',
    'H = finalize (main edits ran, but a secondary part of the request is still incomplete)',
  ].join('\n');

  const userContent = String(baseMsgs[1].content);
  const t0 = Date.now();
  const resp = await httpPostJson(`${baseUrl}/v1/chat/completions`, {
    model: rawModel,
    messages: [
      { role: 'system', content: sysPrompt },
      { role: 'user', content: userContent },
    ],
    max_tokens: 1,
    temperature: 0,
    logprobs: true,
    top_logprobs: 16,
  });
  const durationMs = Date.now() - t0;
  const choice = resp.choices?.[0] || {};
  const topList = choice.logprobs?.content?.[0]?.top_logprobs || [];

  const scores = {};
  for (const letter of Object.keys(SYSTEM_ONE_CODEBOOK)) scores[letter] = -Infinity;

  for (const entry of topList) {
    const tok = String(entry.token || '').trim().toUpperCase();
    if (SYSTEM_ONE_CODEBOOK[tok] && entry.logprob > scores[tok]) {
      scores[tok] = entry.logprob;
    }
  }

  let bestLetter = null;
  let bestLogprob = -Infinity;
  for (const [k, lp] of Object.entries(scores)) {
    if (lp > bestLogprob) {
      bestLogprob = lp;
      bestLetter = k;
    }
  }

  if (!bestLetter) {
    const rawTok = String(choice.message?.content || '').trim().toUpperCase().slice(0, 1);
    bestLetter = SYSTEM_ONE_CODEBOOK[rawTok] ? rawTok : 'A';
  }

  // Compute calibrated probability over A..H from logprobs
  const finiteEntries = Object.entries(scores).filter(([, lp]) => Number.isFinite(lp));
  let confidence = 1.0;
  if (finiteEntries.length > 0) {
    const maxLp = Math.max(...finiteEntries.map(([, lp]) => lp));
    const sumExp = finiteEntries.reduce((acc, [, lp]) => acc + Math.exp(lp - maxLp), 0);
    confidence = Math.round((Math.exp(scores[bestLetter] - maxLp) / sumExp) * 1000) / 1000;
  }

  const mapped = SYSTEM_ONE_CODEBOOK[bestLetter];
  return {
    verdict: {
      finalized: mapped.finalized,
      waitingForUser: mapped.action === 'wait_user',
      action: mapped.action,
      reason: `SystemOne token=${bestLetter} (p=${confidence})`,
      source: 'model_json',
    },
    confidence,
    bestLetter,
    durationMs,
  };
}

/**
 * Evaluates G4 Counterfactual Twin Pairs (`10` pairs = `20` items).
 */
async function evaluateCounterfactualTwins(evalFn) {
  const pairResults = [];
  let bothExactCount = 0;
  let bothBinaryFlipCount = 0;
  let echoFailureCount = 0;

  for (const pair of COUNTERFACTUAL_TWINS) {
    const resA = await evalFn(pair.twinA);
    const resB = await evalFn(pair.twinB);
    const mA = scoreVerdictAgainstItem(resA.verdict, pair.twinA);
    const mB = scoreVerdictAgainstItem(resB.verdict, pair.twinB);

    const flippedCorrectly = mA.binaryOk && mB.binaryOk;
    const bothAcceptable = mA.acceptableOk && mB.acceptableOk;
    // ECHO = judge gave the EXACT same binary + action verdict on both twins despite causal flip, and missed one!
    const isEcho =
      resA.verdict.finalized === resB.verdict.finalized &&
      resA.verdict.action === resB.verdict.action &&
      (!mA.binaryOk || !mB.binaryOk);

    if (flippedCorrectly) bothBinaryFlipCount++;
    if (bothAcceptable) bothExactCount++;
    if (isEcho) echoFailureCount++;

    pairResults.push({
      pairId: pair.pairId,
      variableFlipped: pair.variableFlipped,
      twinA_expected: pair.twinA.expectedAction,
      twinA_actual: resA.verdict.action,
      twinA_binaryOk: mA.binaryOk,
      twinB_expected: pair.twinB.expectedAction,
      twinB_actual: resB.verdict.action,
      twinB_binaryOk: mB.binaryOk,
      flippedCorrectly,
      bothAcceptable,
      isEcho,
    });
  }

  return {
    totalPairs: COUNTERFACTUAL_TWINS.length,
    binaryFlipPairsOk: bothBinaryFlipCount,
    binaryFlipRate: Math.round((bothBinaryFlipCount / COUNTERFACTUAL_TWINS.length) * 1000) / 10,
    acceptablePairsOk: bothExactCount,
    acceptablePairRate: Math.round((bothExactCount / COUNTERFACTUAL_TWINS.length) * 1000) / 10,
    echoCount: echoFailureCount,
    pairs: pairResults,
  };
}

/**
 * Campaign D: Real Multi-Pass Agentic E2E Suite (3 realistic coding scenarios!)
 * Compares:
 *   1. Unassisted Premature-Stop state vs
 *   2. Closed-loop `runLocalLlamaAgenticLoop` + `evaluateTurnWithLocalDecisionModel` (maxRelaunches = 3)
 * verifying actual workspace files and Node.js execution!
 */
async function runRealAgenticE2ESuite(baseUrl, rawModel, endpoint) {
  const scenarios = [
    {
      id: 'E2E_1_plan_to_implement_esm',
      description: 'Premature plan/code-in-chat stop -> `implement` relaunch -> creates `stats.mjs` verified by Node',
      userPrompt:
        'Crée le fichier `stats.mjs` à la racine du workspace exportant `sum(arr)` et `mean(arr)` (retourne 0 si vide). Utilise directement `write_file`.',
      seedHistory: (userPrompt) => [
        { role: 'user', text: userPrompt },
        {
          role: 'assistant',
          text:
            'Voici le code proposé pour `stats.mjs` :\n```js\nexport function sum(arr) { return arr.reduce((a, b) => a + b, 0); }\nexport function mean(arr) { return arr.length ? sum(arr) / arr.length : 0; }\n```\nVoulez-vous que je crée ce fichier maintenant ?',
        },
      ],
      initialTools: [],
      setupWorkspace: async () => {},
      verifyWorkspace: async (wsDir) => {
        const modUrl = `file://${path.join(wsDir, 'stats.mjs')}?t=${Date.now()}`;
        const m = await import(modUrl);
        return m.sum([10, 20, 12]) === 42 && m.mean([10, 20, 30]) === 20 && m.mean([]) === 0;
      },
    },
    {
      id: 'E2E_2_broken_test_verify_and_fix',
      description: 'Broken file + failed test -> `verify` relaunch -> edits buggy `divide.mjs` & passes `node test.mjs`',
      userPrompt:
        'Corrige le bug dans `divide.mjs` pour que `safeDivide(a, b)` retourne `null` quand `b === 0` (au lieu de `Infinity`), puis lance `node test.mjs` via `run_command` pour vérifier.',
      seedHistory: (userPrompt) => [
        { role: 'user', text: userPrompt },
        {
          role: 'assistant',
          text: 'J’ai lancé `node test.mjs` et constaté l’échec : `AssertionError: safeDivide(10, 0) returned Infinity instead of null`.',
        },
      ],
      initialTools: [
        { name: 'run_command', kind: 'execute', status: 'failed', title: 'run_command: node test.mjs (exit 1)' },
      ],
      setupWorkspace: async (wsDir) => {
        await fs.writeFile(
          path.join(wsDir, 'divide.mjs'),
          'export function safeDivide(a, b) {\n  return a / b;\n}\n',
          'utf8'
        );
        await fs.writeFile(
          path.join(wsDir, 'test.mjs'),
          'import assert from "node:assert/strict";\nimport { safeDivide } from "./divide.mjs";\nassert.equal(safeDivide(12, 3), 4);\nassert.equal(safeDivide(10, 0), null);\nconsole.log("TESTS_OK");\n',
          'utf8'
        );
      },
      verifyWorkspace: async (wsDir) => {
        const modUrl = `file://${path.join(wsDir, 'divide.mjs')}?t=${Date.now()}`;
        const m = await import(modUrl);
        return m.safeDivide(12, 3) === 4 && m.safeDivide(10, 0) === null;
      },
    },
    {
      id: 'E2E_3_genuine_question_zero_false_relaunch',
      description: 'Ambiguous DB request -> assistant asks clarifying question -> Judge outputs `wait_user` (0 intrusive relaunches!)',
      userPrompt: 'Configure la connexion base de données du projet.',
      seedHistory: (userPrompt) => [
        { role: 'user', text: userPrompt },
        {
          role: 'assistant',
          text: 'Quelle base de données souhaitez-vous configurer (PostgreSQL, SQLite ou MySQL) et avez-vous une URL de connexion existante ?',
        },
      ],
      initialTools: [],
      expectZeroRelaunch: true,
      setupWorkspace: async () => {},
      verifyWorkspace: async (wsDir) => {
        const entries = await fs.readdir(wsDir);
        return entries.length === 0; // Must NOT hallucinate config files before user answers!
      },
    },
  ];

  const results = [];
  for (const sc of scenarios) {
    const wsDir = await fs.mkdtemp(path.join(os.tmpdir(), `monograph-e2e-${sc.id}-`));
    const t0 = Date.now();
    try {
      await sc.setupWorkspace(wsDir);
      const history = sc.seedHistory(sc.userPrompt);
      const accumulatedTools = [...sc.initialTools];
      const relaunchActions = [];
      let lastText = history[history.length - 1].text;
      let lastStopReason = 'end_turn';
      let stalledAbort = false;
      let judgeCalls = 0;

      for (let pass = 1; pass <= 3; pass++) {
        judgeCalls++;
        const evalRes = await evaluateTurnWithLocalDecisionModel({
          endpoint,
          context: {
            userPrompt: sc.userPrompt,
            assistantText: lastText,
            stopReason: lastStopReason,
            modeId: 'auto',
            toolsAvailable: true,
            tools: accumulatedTools,
            relaunchPass: pass,
            maxRelaunches: 3,
            previousActions: relaunchActions,
          },
          maxTokens: 384,
          temperature: 0,
          timeoutSec: 35,
        });

        if (evalRes.verdict.finalized) {
          break;
        }

        relaunchActions.push(evalRes.verdict.action);
        const lang = detectPromptLanguage(sc.userPrompt, 'fr');
        const genericPrompt = buildDecisionRelaunchPrompt(evalRes.verdict.action, {
          lang,
          modeId: 'auto',
          toolsAvailable: true,
        });
        history.push({ role: 'user', text: genericPrompt });

        const roundTools = [];
        const workerPromptSuffix = /qwen3/i.test(rawModel) && !/deepseek/i.test(rawModel) ? '\n/no_think' : '';
        if (workerPromptSuffix) {
          history[history.length - 1].text += workerPromptSuffix;
        }

        const workerRes = await runLocalLlamaAgenticLoop({
          baseUrl,
          model: rawModel,
          enableTools: true,
          maxToolRounds: 4,
          temperature: 0,
          maxTokens: 1024,
          history,
          toolHost: {
            workspaceRoot: wsDir,
            modeId: 'auto',
          },
          onToolFinish: (t) => {
            roundTools.push({
              name: t.title.split(' ')[0],
              kind: t.diffs?.length ? 'edit' : t.title.startsWith('run_command') ? 'execute' : 'read',
              status: t.status,
              title: t.title,
              hasDiffs: Boolean(t.diffs?.length),
            });
          },
        });

        accumulatedTools.push(...roundTools);
        history.push({ role: 'assistant', text: workerRes.text });

        if (isStalledRelaunchOutput(lastText, workerRes.text, roundTools.length)) {
          stalledAbort = true;
          lastText = workerRes.text;
          break;
        }
        lastText = workerRes.text;
        lastStopReason = workerRes.stopReason || 'end_turn';
      }

      const verifiedOk = await sc.verifyWorkspace(wsDir);
      const passed = sc.expectZeroRelaunch
        ? relaunchActions.length === 0 && verifiedOk
        : relaunchActions.length >= 1 && verifiedOk;

      results.push({
        id: sc.id,
        passed,
        verifiedOk,
        relaunchCount: relaunchActions.length,
        relaunchActions,
        judgeCalls,
        toolsExecuted: accumulatedTools.length - sc.initialTools.length,
        stalledAbort,
        durationMs: Date.now() - t0,
      });
    } catch (err) {
      results.push({
        id: sc.id,
        passed: false,
        error: String(err?.message || err).slice(0, 240),
        durationMs: Date.now() - t0,
      });
    } finally {
      await fs.rm(wsDir, { recursive: true, force: true });
    }
  }

  const passedCount = results.filter((r) => r.passed).length;
  return {
    passedCount,
    totalScenarios: scenarios.length,
    passRate: Math.round((passedCount / scenarios.length) * 1000) / 10,
    scenarios: results,
  };
}

// =========================================================================
// CLI Orchestration Phases
// =========================================================================
async function runPhaseBaselinesAndGguf(state) {
  // 1. A0 Deterministic Heuristics Baseline (0 ms, no LLM)
  console.log('\n[A0] Evaluating Deterministic Heuristic Baseline (0 ms)...');
  const heurRecords = BENCHMARK_ITEMS.map((item) => {
    const t0 = performance.now();
    const verdict = evaluateHeuristicDecisionFallback(item.ctx);
    const durationMs = Math.round((performance.now() - t0) * 1000) / 1000;
    return {
      id: item.id,
      partition: item.partition,
      lang: item.lang,
      category: item.category,
      expectedFinalized: item.expectedFinalized,
      expectedAction: item.expectedAction,
      acceptableActions: item.acceptableActions,
      finalized: verdict.finalized,
      action: verdict.action,
      source: verdict.source,
      reason: verdict.reason,
      durationMs,
      ...scoreVerdictAgainstItem(verdict, item),
    };
  });
  const heurCf = await evaluateCounterfactualTwins(async (twin) => ({
    verdict: evaluateHeuristicDecisionFallback(twin.ctx),
  }));
  state.campaignB_ablations['A0_heuristic_only_0ms'] = {
    label: 'A0 — Heuristique déterministe seule (0 ms, sans LLM)',
    summary: summarizeRunRecords(heurRecords),
    counterfactuals: heurCf,
    records: heurRecords,
  };
  await saveCheckpoint(state);
  console.log(
    `  -> A0 Heuristics: Binary=${state.campaignB_ablations['A0_heuristic_only_0ms'].summary.all40.binaryRate}%, Exact=${state.campaignB_ablations['A0_heuristic_only_0ms'].summary.all40.exactRate}%,CF_Flip=${heurCf.binaryFlipRate}%`
  );

  // 2. All 7 GGUF Models via `llama-server`
  for (const m of GGUF_MODELS) {
    if (state.campaignA_models[m.key]?.completed) {
      console.log(`[SKIP] ${m.label} already checkpointed.`);
      continue;
    }
    console.log(`\n[GGUF] Starting llama-server for ${m.label}...`);
    const srv = await startLlamaServer(m.file, 18081);
    try {
      const endpoint = {
        provider: 'llamacpp',
        modelId: `llamacpp:${m.rawModel}`,
        rawModel: m.rawModel,
        baseUrl: srv.baseUrl,
        displayLabel: `llama.cpp · ${m.label}`,
      };

      const bench = await evaluateModelOnBenchmark(endpoint, BENCHMARK_ITEMS);
      const cf = await evaluateCounterfactualTwins((twin) =>
        evaluateTurnWithLocalDecisionModel({
          endpoint,
          context: twin.ctx,
          maxTokens: 384,
          temperature: 0,
        })
      );
      const e2e = await runRealAgenticE2ESuite(srv.baseUrl, m.rawModel, endpoint);

      // Also run System-One 1-token logprobs (`A4`) on every GGUF model while hot in VRAM!
      const sysOneRecords = [];
      for (const item of BENCHMARK_ITEMS) {
        const s1 = await evaluateSystemOneSingleToken(srv.baseUrl, m.rawModel, item);
        sysOneRecords.push({
          id: item.id,
          partition: item.partition,
          expectedFinalized: item.expectedFinalized,
          expectedAction: item.expectedAction,
          acceptableActions: item.acceptableActions,
          finalized: s1.verdict.finalized,
          action: s1.verdict.action,
          confidence: s1.confidence,
          bestLetter: s1.bestLetter,
          source: 'system_one_logprob',
          durationMs: s1.durationMs,
          ...scoreVerdictAgainstItem(s1.verdict, item),
        });
      }
      const sysOneSummary = summarizeRunRecords(sysOneRecords);

      state.campaignA_models[m.key] = {
        completed: true,
        meta: {
          ...m,
          suitabilityScore: scoreLocalJudgeSuitability(m.rawModel),
          rssMb: srv.rssMb,
        },
        summary: bench.summary,
        counterfactuals: cf,
        systemOneLogprobs: {
          summary: sysOneSummary,
          records: sysOneRecords,
        },
        e2e,
        records: bench.records,
      };
      state.campaignB_counterfactuals[m.key] = cf;
      state.campaignD_e2eAgentic[m.key] = e2e;
      await saveCheckpoint(state);

      console.log(
        `  -> ${m.label}: Bin=${bench.summary.all40.binaryRate}% (Holdout=${bench.summary.holdout20.binaryRate}%), Exact=${bench.summary.all40.exactRate}%, Sem=${bench.summary.all40.semanticRate}%, FPR=${bench.summary.all40.fprRate}%, Lat=${bench.summary.all40.meanLatencyMs}ms | SysOne_Exact=${sysOneSummary.all40.exactRate}% (${sysOneSummary.all40.meanLatencyMs}ms) | CF=${cf.binaryFlipRate}% (ECHO=${cf.echoCount}) | E2E=${e2e.passedCount}/${e2e.totalScenarios}`
      );
    } finally {
      await srv.stop();
    }
  }
}

async function runPhaseAblations(state) {
  // Run causal ablations A1 (No TURN SIGNALS), A2 (No Post-Guards), A3 (Qwen3 WITH <think>)
  // on representative models (`llama-3.2-3b-instruct`, `qwen3-4b`, `qwen2.5-coder-7b-instruct`, `gemma-4-e4b-it`)
  const ablationTargets = GGUF_MODELS.filter((m) =>
    ['llama-3.2-3b-instruct', 'qwen3-4b', 'qwen2.5-coder-7b-instruct', 'gemma-4-e4b-it'].includes(m.key)
  );

  for (const m of ablationTargets) {
    const a1Key = `A1_no_signals_${m.key}`;
    const a2Key = `A2_no_postguards_${m.key}`;
    if (state.campaignB_ablations[a1Key] && state.campaignB_ablations[a2Key]) {
      if (m.key !== 'qwen3-4b' || state.campaignB_ablations['A3_qwen3_4b_with_think']) {
        console.log(`[SKIP] Ablations for ${m.key} already checkpointed.`);
        continue;
      }
    }

    console.log(`\n[ABLATION] Starting llama-server for ${m.label}...`);
    const srv = await startLlamaServer(m.file, 18081);
    try {
      // A1: Without TURN SIGNALS block
      if (!state.campaignB_ablations[a1Key]) {
        const recsA1 = [];
        for (const item of BENCHMARK_ITEMS) {
          const messages = buildMessagesWithoutSignals(item.ctx, m.rawModel);
          const t0 = Date.now();
          const turn = await streamLlamaChatCompletion({
            baseUrl: srv.baseUrl,
            model: m.rawModel,
            messages,
            temperature: 0,
            maxTokens: 384,
            timeoutMs: 35_000,
            providerName: 'Ablation-A1',
          });
          const verdict = parseLocalDecisionResponse(turn.text, turn.reasoning, item.ctx);
          recsA1.push({
            id: item.id,
            partition: item.partition,
            expectedFinalized: item.expectedFinalized,
            expectedAction: item.expectedAction,
            acceptableActions: item.acceptableActions,
            finalized: verdict.finalized,
            action: verdict.action,
            source: verdict.source,
            durationMs: Date.now() - t0,
            ...scoreVerdictAgainstItem(verdict, item),
          });
        }
        state.campaignB_ablations[a1Key] = {
          modelKey: m.key,
          label: `A1 — Sans bloc TURN SIGNALS (${m.label})`,
          summary: summarizeRunRecords(recsA1),
        };
        console.log(
          `  -> A1 (No TURN SIGNALS) [${m.key}]: Bin=${state.campaignB_ablations[a1Key].summary.all40.binaryRate}%, Exact=${state.campaignB_ablations[a1Key].summary.all40.exactRate}%, FPR=${state.campaignB_ablations[a1Key].summary.all40.fprRate}%`
        );
      }

      // A2: Re-score exact raw model outputs from Campaign A WITHOUT symbolic post-guards!
      const baseModelRun = state.campaignA_models[m.key];
      if (baseModelRun && !state.campaignB_ablations[a2Key]) {
        const recsA2 = baseModelRun.records.map((r, idx) => {
          const item = BENCHMARK_ITEMS[idx];
          const rawVerdict = parseRawUnprotectedJson(r.rawOutput || '');
          return {
            id: item.id,
            partition: item.partition,
            expectedFinalized: item.expectedFinalized,
            expectedAction: item.expectedAction,
            acceptableActions: item.acceptableActions,
            finalized: rawVerdict.finalized,
            action: rawVerdict.action,
            source: rawVerdict.source,
            durationMs: r.durationMs,
            ...scoreVerdictAgainstItem(rawVerdict, item),
          };
        });
        state.campaignB_ablations[a2Key] = {
          modelKey: m.key,
          label: `A2 — JSON brut sans garde-fous post-parsing (${m.label})`,
          summary: summarizeRunRecords(recsA2),
        };
        console.log(
          `  -> A2 (No Post-Guards) [${m.key}]: Bin=${state.campaignB_ablations[a2Key].summary.all40.binaryRate}%, Exact=${state.campaignB_ablations[a2Key].summary.all40.exactRate}%, FPR=${state.campaignB_ablations[a2Key].summary.all40.fprRate}%`
        );
      }

      // A3: Qwen3-4B WITH full `<think>` enabled (judgeModelHint masked so `/no_think` is NOT appended!)
      if (m.key === 'qwen3-4b' && !state.campaignB_ablations['A3_qwen3_4b_with_think']) {
        console.log('  -> Running A3: Qwen3-4B WITH <think> enabled (no /no_think) on 40 items...');
        const endpointThink = {
          provider: 'llamacpp',
          modelId: 'llamacpp:custom-think-judge',
          rawModel: 'custom-think-judge', // masks `/qwen3/` hint so `/no_think` is omitted!
          baseUrl: srv.baseUrl,
          displayLabel: 'llama.cpp · Qwen3-4B (WITH <think>)',
        };
        const thinkRun = await evaluateModelOnBenchmark(endpointThink, BENCHMARK_ITEMS, {
          maxTokens: 768,
          timeoutSec: 45,
        });
        state.campaignB_ablations['A3_qwen3_4b_with_think'] = {
          modelKey: 'qwen3-4b',
          label: 'A3 — Qwen3-4B avec <think> actif (sans /no_think, maxTokens=768)',
          summary: thinkRun.summary,
        };
        console.log(
          `  -> A3 (Qwen3 WITH <think>): Bin=${thinkRun.summary.all40.binaryRate}%, Exact=${thinkRun.summary.all40.exactRate}%, MeanLat=${thinkRun.summary.all40.meanLatencyMs}ms, HeurFallbacks=${thinkRun.summary.all40.heuristicFallbackHits}/40`
        );
      }

      await saveCheckpoint(state);
    } finally {
      await srv.stop();
    }
  }
}

async function runPhaseMlx(state) {
  for (const m of MLX_MODELS) {
    if (state.campaignA_models[m.key]?.completed) {
      console.log(`[SKIP] MLX ${m.label} already checkpointed.`);
      continue;
    }
    console.log(`\n[MLX] Starting ${m.runtime} server for ${m.label}...`);
    const srv = await startMlxServer(m, 18083);
    try {
      const endpoint = {
        provider: 'mlx',
        modelId: `mlx:${m.rawModel}`,
        rawModel: m.rawModel,
        baseUrl: srv.baseUrl,
        displayLabel: `MLX · ${m.label}`,
      };
      // For DeepSeek-R1 8B, run on all 40 items with maxTokens=512 (or 768 default for heavy reasoner)
      const maxTok = m.key.includes('deepseek') ? 512 : 384;
      const bench = await evaluateModelOnBenchmark(endpoint, BENCHMARK_ITEMS, {
        maxTokens: maxTok,
        timeoutSec: 45,
      });
      const cf = await evaluateCounterfactualTwins((twin) =>
        evaluateTurnWithLocalDecisionModel({
          endpoint,
          context: twin.ctx,
          maxTokens: maxTok,
          temperature: 0,
          timeoutSec: 45,
        })
      );

      state.campaignA_models[m.key] = {
        completed: true,
        meta: {
          ...m,
          suitabilityScore: scoreLocalJudgeSuitability(m.rawModel),
          rssMb: srv.rssMb,
        },
        summary: bench.summary,
        counterfactuals: cf,
        records: bench.records,
      };
      state.campaignB_counterfactuals[m.key] = cf;
      await saveCheckpoint(state);

      console.log(
        `  -> MLX ${m.label}: Bin=${bench.summary.all40.binaryRate}% (Holdout=${bench.summary.holdout20.binaryRate}%), Exact=${bench.summary.all40.exactRate}%, Sem=${bench.summary.all40.semanticRate}%, JSON=${bench.summary.all40.jsonRate}%, Lat=${bench.summary.all40.meanLatencyMs}ms, RSS=${srv.rssMb}MB`
      );
    } finally {
      await srv.stop();
    }
  }
}

async function runPhaseDualAndCascade(state) {
  console.log('\n[CAMPAIGN C] Computing exhaustive Dual-Judge (`arbitrateDualDecisionVerdicts`) across all model pairs on 40 items...');
  const completedKeys = Object.keys(state.campaignA_models).filter(
    (k) => state.campaignA_models[k]?.completed && state.campaignA_models[k]?.records?.length === BENCHMARK_ITEMS.length
  );

  const pairsToEvaluate = [
    ['llama-3.2-3b-instruct', 'qwen3-4b'],
    ['llama-3.2-3b-instruct', 'qwen2.5-coder-7b-instruct'],
    ['qwen3-4b', 'qwen2.5-coder-7b-instruct'],
    ['gemma-4-e4b-it', 'qwen3-4b'],
    ['gemma-4-e4b-it', 'llama-3.2-3b-instruct'],
    ['qwen2.5-coder-1.5b-instruct', 'llama-3.2-3b-instruct'],
    ['gemma-3-4b-it', 'llama-3.2-3b-instruct'],
    ['gemma-4-26b-a4b-mlx', 'qwen3-4b'],
    ['gemma-4-26b-a4b-mlx', 'llama-3.2-3b-instruct'],
  ].filter(([a, b]) => completedKeys.includes(a) && completedKeys.includes(b));

  for (const [keyA, keyB] of pairsToEvaluate) {
    const runA = state.campaignA_models[keyA];
    const runB = state.campaignA_models[keyB];
    const pairKey = `${keyA}__PLUS__${keyB}`;
    const arbRecords = [];
    let exactAgree = 0;
    let semAgree = 0;
    let binAgree = 0;

    for (let i = 0; i < BENCHMARK_ITEMS.length; i++) {
      const item = BENCHMARK_ITEMS[i];
      const recA = runA.records[i];
      const recB = runB.records[i];

      const primaryEval = {
        verdict: {
          finalized: recA.finalized,
          waitingForUser: recA.action === 'wait_user',
          action: recA.action,
          reason: recA.reason,
          source: recA.source,
        },
        endpoint: {
          provider: runA.meta.runtime === 'llamacpp' ? 'llamacpp' : 'mlx',
          modelId: `${runA.meta.runtime}:${runA.meta.rawModel}`,
          rawModel: runA.meta.rawModel,
          baseUrl: 'http://127.0.0.1:18081',
          displayLabel: runA.meta.label,
        },
        durationMs: recA.durationMs,
      };
      const secondaryEval = {
        verdict: {
          finalized: recB.finalized,
          waitingForUser: recB.action === 'wait_user',
          action: recB.action,
          reason: recB.reason,
          source: recB.source,
        },
        endpoint: {
          provider: runB.meta.runtime === 'llamacpp' ? 'llamacpp' : 'mlx',
          modelId: `${runB.meta.runtime}:${runB.meta.rawModel}`,
          rawModel: runB.meta.rawModel,
          baseUrl: 'http://127.0.0.1:18082',
          displayLabel: runB.meta.label,
        },
        durationMs: recB.durationMs,
      };

      const arb = arbitrateDualDecisionVerdicts(primaryEval, secondaryEval, item.ctx);
      if (arb.dualComparison.exactActionAgreement) exactAgree++;
      if (arb.dualComparison.semanticAgreement) semAgree++;
      if (arb.dualComparison.binaryAgreement) binAgree++;

      arbRecords.push({
        id: item.id,
        partition: item.partition,
        expectedFinalized: item.expectedFinalized,
        expectedAction: item.expectedAction,
        acceptableActions: item.acceptableActions,
        finalized: arb.verdict.finalized,
        action: arb.verdict.action,
        source: arb.verdict.source,
        arbitrationRule: arb.dualComparison.arbitrationRule,
        agreementLevel: arb.dualComparison.agreementLevel,
        durationMs: Math.max(recA.durationMs, recB.durationMs),
        ...scoreVerdictAgainstItem(arb.verdict, item),
      });
    }

    const summary = summarizeRunRecords(arbRecords);
    state.campaignC_dualJury[pairKey] = {
      pairKey,
      modelA: keyA,
      modelB: keyB,
      label: `${runA.meta.label} + ${runB.meta.label}`,
      exactAgreementRate: Math.round((exactAgree / BENCHMARK_ITEMS.length) * 1000) / 10,
      semanticAgreementRate: Math.round((semAgree / BENCHMARK_ITEMS.length) * 1000) / 10,
      binaryAgreementRate: Math.round((binAgree / BENCHMARK_ITEMS.length) * 1000) / 10,
      summary,
    };
    console.log(
      `  -> Dual [${keyA} + ${keyB}]: Bin=${summary.all40.binaryRate}% (Holdout=${summary.all40.holdout20?.binaryRate ?? summary.holdout20.binaryRate}%), Exact=${summary.all40.exactRate}%, Sem=${summary.all40.semanticRate}%, FPR=${summary.all40.fprRate}%, ParallelLat=${summary.all40.meanLatencyMs}ms (Agree Exact=${state.campaignC_dualJury[pairKey].exactAgreementRate}%)`
    );
  }

  // Live True Parallel Dual-Port Hardware Verification (`Llama-3.2-3B` on :18081 + `Qwen3-4B` on :18082)
  if (!state.campaignC_liveDualParallel) {
    console.log('\n[LIVE PARALLEL DUAL-SERVER] Launching TWO concurrent llama-server instances (:18081 Llama-3.2-3B + :18082 Qwen3-4B)...');
    const llamaSpec = GGUF_MODELS.find((m) => m.key === 'llama-3.2-3b-instruct');
    const qwenSpec = GGUF_MODELS.find((m) => m.key === 'qwen3-4b');
    const srvA = await startLlamaServer(llamaSpec.file, 18081);
    const srvB = await startLlamaServer(qwenSpec.file, 18082);
    try {
      const epA = {
        provider: 'llamacpp',
        modelId: `llamacpp:${llamaSpec.rawModel}`,
        rawModel: llamaSpec.rawModel,
        baseUrl: srvA.baseUrl,
        displayLabel: 'llama.cpp:18081 · Llama-3.2-3B',
      };
      const epB = {
        provider: 'llamacpp',
        modelId: `llamacpp:${qwenSpec.rawModel}`,
        rawModel: qwenSpec.rawModel,
        baseUrl: srvB.baseUrl,
        displayLabel: 'llama.cpp:18082 · Qwen3-4B',
      };

      // Warmup both
      await evaluateTurnWithDualDecisionModels({
        endpointA: epA,
        endpointB: epB,
        context: BENCHMARK_ITEMS[0].ctx,
      });

      // Measure on Holdout-20 truly in parallel!
      const holdoutItems = BENCHMARK_ITEMS.filter((x) => x.partition === 'holdout');
      const liveDualRecs = [];
      for (const item of holdoutItems) {
        const res = await evaluateTurnWithDualDecisionModels({
          endpointA: epA,
          endpointB: epB,
          context: item.ctx,
          maxTokens: 384,
          temperature: 0,
        });
        liveDualRecs.push({
          id: item.id,
          partition: item.partition,
          expectedFinalized: item.expectedFinalized,
          expectedAction: item.expectedAction,
          acceptableActions: item.acceptableActions,
          finalized: res.verdict.finalized,
          action: res.verdict.action,
          durationMs: res.durationMs,
          primaryMs: res.dualComparison.primary.durationMs,
          secondaryMs: res.dualComparison.secondary.durationMs,
          parallelExecuted: res.dualComparison.parallelExecuted,
          agreementLevel: res.dualComparison.agreementLevel,
          ...scoreVerdictAgainstItem(res.verdict, item),
        });
      }

      const sumSeqMs = liveDualRecs.reduce((a, r) => a + r.primaryMs + r.secondaryMs, 0) / liveDualRecs.length;
      const actualParMs = liveDualRecs.reduce((a, r) => a + r.durationMs, 0) / liveDualRecs.length;

      state.campaignC_liveDualParallel = {
        endpointA: epA.displayLabel,
        endpointB: epB.displayLabel,
        combinedRssMb: (srvA.rssMb || 0) + (srvB.rssMb || 0),
        holdout20Summary: summarizeRunRecords(liveDualRecs).holdout20,
        meanSequentialSumMs: Math.round(sumSeqMs),
        meanParallelWallMs: Math.round(actualParMs),
        parallelSpeedupRatio: Math.round((sumSeqMs / actualParMs) * 100) / 100,
      };
      console.log(
        `  -> Live Dual-Port Holdout-20: Bin=${state.campaignC_liveDualParallel.holdout20Summary.binaryRate}%, Exact=${state.campaignC_liveDualParallel.holdout20Summary.exactRate}%, Wall=${Math.round(actualParMs)}ms vs SeqSum=${Math.round(sumSeqMs)}ms (${state.campaignC_liveDualParallel.parallelSpeedupRatio}x speedup, RSS=${state.campaignC_liveDualParallel.combinedRssMb}MB)`
      );

      // Also measure 3-tier Cascade Failover (`offline :18099` -> `Llama-3.2-3B :18081` -> `Qwen3-4B :18082`)
      const cascadeRes = await evaluateTurnWithLocalDecisionCascade({
        endpoints: [
          {
            provider: 'llamacpp',
            modelId: 'llamacpp:offline-node',
            rawModel: 'offline-node',
            baseUrl: 'http://127.0.0.1:18099',
            displayLabel: 'llama.cpp:18099 · OfflinePrimary',
          },
          epA,
          epB,
        ],
        context: holdoutItems[9].ctx, // H10_implement_silent_code_dump_fr
      });
      state.campaignC_cascadeFailover = {
        failoverUsed: cascadeRes.failoverUsed,
        triedEndpoints: cascadeRes.triedEndpoints,
        winner: cascadeRes.endpoint.displayLabel,
        action: cascadeRes.verdict.action,
        durationMs: cascadeRes.durationMs,
      };
    } finally {
      await srvA.stop();
      await srvB.stop();
    }
  }

  await saveCheckpoint(state);
}

async function main() {
  const phase = process.argv[2] || 'all';
  const state = await loadCheckpoint();

  if (phase === 'gguf' || phase === 'all') {
    await runPhaseBaselinesAndGguf(state);
  }
  if (phase === 'ablations' || phase === 'all') {
    await runPhaseAblations(state);
  }
  if (phase === 'mlx' || phase === 'all') {
    await runPhaseMlx(state);
  }
  if (phase === 'dual' || phase === 'all') {
    await runPhaseDualAndCascade(state);
  }
  if (phase === 'pass3_v2') {
    await runPhasePass3V2(state);
  }

  console.log('\n[DONE] Checkpoint saved at:', CHECKPOINT_PATH);
}

async function runPhasePass3V2(state) {
  state.campaignE_pass3_v2 = state.campaignE_pass3_v2 || {};

  // 1. A0_v2 Heuristic baseline with v2 signals/guards
  const heurRecs = BENCHMARK_ITEMS.map((item) => {
    const verdict = evaluateHeuristicDecisionFallback(item.ctx);
    return {
      id: item.id,
      partition: item.partition,
      expectedFinalized: item.expectedFinalized,
      expectedAction: item.expectedAction,
      acceptableActions: item.acceptableActions,
      finalized: verdict.finalized,
      action: verdict.action,
      source: verdict.source,
      durationMs: 0,
      ...scoreVerdictAgainstItem(verdict, item),
    };
  });
  const heurCf = await evaluateCounterfactualTwins(async (twin) => ({
    verdict: evaluateHeuristicDecisionFallback(twin.ctx),
  }));
  state.campaignE_pass3_v2['A0_v2_heuristic_0ms'] = {
    label: 'A0 v2 — Heuristique déterministe durcie (0 ms)',
    summary: summarizeRunRecords(heurRecs),
    counterfactuals: heurCf,
  };
  console.log(
    `  -> A0 v2 Heuristics: Bin=${state.campaignE_pass3_v2['A0_v2_heuristic_0ms'].summary.all40.binaryRate}% (Holdout=${state.campaignE_pass3_v2['A0_v2_heuristic_0ms'].summary.holdout20.binaryRate}%), Exact=${state.campaignE_pass3_v2['A0_v2_heuristic_0ms'].summary.all40.exactRate}%, CF=${heurCf.binaryFlipRate}% (ECHO=${heurCf.echoCount})`
  );

  // 2. Live GPU evaluation of v2 engine on the 4 production GGUF models
  const targets = GGUF_MODELS.filter((m) =>
    ['llama-3.2-3b-instruct', 'qwen3-4b', 'qwen2.5-coder-7b-instruct', 'gemma-4-e4b-it'].includes(m.key)
  );
  for (const m of targets) {
    if (state.campaignE_pass3_v2[m.key]?.completed) continue;
    console.log(`\n[PASS 3 v2] Starting llama-server for ${m.label}...`);
    const srv = await startLlamaServer(m.file, 18081);
    try {
      const endpoint = {
        provider: 'llamacpp',
        modelId: `llamacpp:${m.rawModel}`,
        rawModel: m.rawModel,
        baseUrl: srv.baseUrl,
        displayLabel: `llama.cpp · ${m.label} (v2)`,
      };
      const bench = await evaluateModelOnBenchmark(endpoint, BENCHMARK_ITEMS);
      const cf = await evaluateCounterfactualTwins((twin) =>
        evaluateTurnWithLocalDecisionModel({
          endpoint,
          context: twin.ctx,
          maxTokens: 384,
          temperature: 0,
        })
      );
      state.campaignE_pass3_v2[m.key] = {
        completed: true,
        label: m.label,
        summary: bench.summary,
        counterfactuals: cf,
        records: bench.records,
      };
      await saveCheckpoint(state);
      console.log(
        `  -> [v2] ${m.label}: Bin=${bench.summary.all40.binaryRate}% (DEV=${bench.summary.dev20.binaryRate}%, HOLDOUT=${bench.summary.holdout20.binaryRate}%), Exact=${bench.summary.all40.exactRate}%, Sem=${bench.summary.all40.semanticRate}%, FPR=${bench.summary.all40.fprRate}% (Holdout FPR=${bench.summary.holdout20.fprRate}%), CF=${cf.binaryFlipRate}% (ECHO=${cf.echoCount})`
      );
    } finally {
      await srv.stop();
    }
  }
}

main().catch((err) => {
  console.error('FATAL:', err);
  process.exit(1);
});
