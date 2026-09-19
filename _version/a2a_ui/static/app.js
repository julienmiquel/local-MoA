/**
 * Universal A2A Protocol Studio — Client Application
 * Interacts with `_version/v1` (`http://127.0.0.1:8000`) or any A2A-compliant endpoint.
 */

const presetSelect = document.getElementById("presetSelect");
const a2aEndpointInput = document.getElementById("a2aEndpointInput");
const architectureSelect = document.getElementById("architectureSelect");
const reflectionSelect = document.getElementById("reflectionSelect");
const rpcMethodSelect = document.getElementById("rpcMethodSelect");
const transportModeSelect = document.getElementById("transportModeSelect");
const connectBtn = document.getElementById("connectBtn");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const activeTargetLabel = document.getElementById("activeTargetLabel");
const llamaStatusBadge = document.getElementById("llamaStatusBadge");

const agentCardSummary = document.getElementById("agentCardSummary");
const protocolVersionBadge = document.getElementById("protocolVersionBadge");
const skillsCountBadge = document.getElementById("skillsCountBadge");
const skillsList = document.getElementById("skillsList");
const rawAgentCardPre = document.getElementById("rawAgentCardPre");

const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const clearChatBtn = document.getElementById("clearChatBtn");

const telemetryContainer = document.getElementById("telemetryContainer");
const rpcRequestPre = document.getElementById("rpcRequestPre");
const rpcResponsePre = document.getElementById("rpcResponsePre");
const copyCurlBtn = document.getElementById("copyCurlBtn");
const copyResponseBtn = document.getElementById("copyResponseBtn");

let lastRpcRequest = null;
let lastRpcResponse = null;
let currentContextId = "ctx_" + Math.random().toString(36).substring(2, 10);

// Preset dropdown handler
presetSelect.addEventListener("change", () => {
  if (presetSelect.value !== "custom") {
    a2aEndpointInput.value = presetSelect.value;
    discoverAgentCard();
  } else {
    a2aEndpointInput.focus();
  }
});

connectBtn.addEventListener("click", () => {
  discoverAgentCard();
});

// Inspector Tabs switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    const targetTab = document.getElementById(btn.dataset.tab);
    if (targetTab) targetTab.classList.add("active");
  });
});

// Quick Prompt Chips
document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const p = chip.dataset.prompt || "";
    promptInput.value = p;
    sendA2AMessage(p);
  });
});

// Enter key submits form (Shift+Enter inserts newline)
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (promptInput.value.trim()) {
      sendA2AMessage(promptInput.value.trim());
    }
  }
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (promptInput.value.trim()) {
    sendA2AMessage(promptInput.value.trim());
  }
});

clearChatBtn.addEventListener("click", () => {
  chatMessages.innerHTML = "";
  currentContextId = "ctx_" + Math.random().toString(36).substring(2, 10);
});

copyCurlBtn.addEventListener("click", () => {
  if (!lastRpcRequest) return;
  const target = a2aEndpointInput.value.trim().replace(/\/$/, "") + "/";
  const curlCmd = `curl -X POST ${target} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(lastRpcRequest)}'`;
  navigator.clipboard.writeText(curlCmd);
  copyCurlBtn.textContent = "✅ Copié !";
  setTimeout(() => (copyCurlBtn.textContent = "📋 Copier cURL"), 1500);
});

copyResponseBtn.addEventListener("click", () => {
  if (!lastRpcResponse) return;
  navigator.clipboard.writeText(JSON.stringify(lastRpcResponse, null, 2));
  copyResponseBtn.textContent = "✅ Copié !";
  setTimeout(() => (copyResponseBtn.textContent = "📋 Copier JSON"), 1500);
});

/**
 * Discovers the target A2A server's AgentCard (`/.well-known/agent.json`)
 */
async function discoverAgentCard() {
  const target = a2aEndpointInput.value.trim().replace(/\/$/, "");
  activeTargetLabel.textContent = target;
  statusDot.className = "dot offline";
  statusText.textContent = "Découverte A2A...";

  try {
    let card = null;
    let health = null;
    let pingMs = 0;

    if (transportModeSelect.value === "proxy") {
      const res = await fetch(`/api/proxy/discover?target=${encodeURIComponent(target)}`);
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "Échec de découverte");
      card = data.agent_card;
      health = data.health;
      pingMs = data.ping_ms || 0;
    } else {
      const t0 = performance.now();
      const res = await fetch(`${target}/.well-known/agent.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      card = await res.json();
      pingMs = Math.round(performance.now() - t0);
    }

    statusDot.className = "dot online";
    statusText.textContent = `Connecté (${card.name || "Agent A2A"}) · ${pingMs} ms`;
    protocolVersionBadge.textContent = `v${card.protocolVersion || card.version || "1.0"}`;
    rawAgentCardPre.textContent = JSON.stringify(card, null, 2);

    if (health && typeof health.llama_server_healthy !== "undefined") {
      llamaStatusBadge.textContent = health.llama_server_healthy
        ? "🟢 llama-server Metal MPS: Prêt"
        : "🟡 llama-server: Auto-Start";
    } else {
      llamaStatusBadge.textContent = "🟢 Endpoint A2A Actif";
    }

    renderAgentCard(card);
  } catch (err) {
    statusDot.className = "dot error";
    statusText.textContent = `Hors-ligne (${err.message})`;
    llamaStatusBadge.textContent = "🔴 Serveur A2A non joint";
    agentCardSummary.innerHTML = `<div class="empty-hint">Impossible de joindre <code>${escapeHtml(target)}</code>.<br/>Lancez <code>./run_moa_a2a.sh --serve</code> dans <code>_version/v1</code>.</div>`;
  }
}

function renderAgentCard(card) {
  const caps = card.capabilities || {};
  const capBadges = [];
  if (caps.streaming) capBadges.push('<span class="cap-badge">Streaming SSE</span>');
  if (caps.stateTransitionHistory) capBadges.push('<span class="cap-badge">State History</span>');
  capBadges.push('<span class="cap-badge">JSON-RPC 2.0</span>');

  agentCardSummary.innerHTML = `
    <div class="card-kv"><strong>Nom :</strong> ${escapeHtml(card.name || "N/A")}</div>
    <div class="card-kv"><strong>Version :</strong> ${escapeHtml(card.version || "1.0.0")}</div>
    <div class="card-kv"><strong>URL :</strong> <code>${escapeHtml(card.url || "")}</code></div>
    <div class="card-kv">${escapeHtml(card.description || "")}</div>
    <div class="cap-badges">${capBadges.join("")}</div>
  `;

  const skills = Array.isArray(card.skills) ? card.skills : [];
  skillsCountBadge.textContent = String(skills.length);
  skillsList.innerHTML = skills
    .map(
      (s) => `
      <div class="skill-item">
        <h4>${escapeHtml(s.name || s.id || "Skill")}</h4>
        <p>${escapeHtml(s.description || "")}</p>
      </div>
    `
    )
    .join("");
}

/**
 * Sends a standard A2A JSON-RPC 2.0 message (`message/send` or `tasks/send`)
 */
async function sendA2AMessage(promptText) {
  const target = a2aEndpointInput.value.trim().replace(/\/$/, "");
  const method = rpcMethodSelect.value;
  const selectedArch = architectureSelect ? architectureSelect.value : "topo_google_adk_supreme_moa";
  const selectedReflection = reflectionSelect ? reflectionSelect.value : "NONE";

  promptInput.value = "";
  sendBtn.disabled = true;

  appendUserBubble(promptText);
  const loadingBubble = appendAgentLoadingBubble(
    target,
    `${method} · ${selectedArch} · Réflexion: ${selectedReflection}`
  );

  const reqId = "req_" + Math.random().toString(36).substring(2, 9);
  const msgId = "msg_" + Math.random().toString(36).substring(2, 9);

  const rpcPayload = {
    jsonrpc: "2.0",
    id: reqId,
    method: method,
    params: {
      contextId: currentContextId,
      architecture: selectedArch,
      reflection_level: selectedReflection,
      metadata: {
        architecture: selectedArch,
        reflection_level: selectedReflection,
      },
      message: {
        kind: "message",
        messageId: msgId,
        role: "user",
        contextId: currentContextId,
        metadata: {
          architecture: selectedArch,
          reflection_level: selectedReflection,
        },
        parts: [
          {
            kind: "text",
            type: "text",
            text: promptText,
          },
        ],
      },
    },
  };

  lastRpcRequest = rpcPayload;
  rpcRequestPre.textContent = JSON.stringify(rpcPayload, null, 2);

  try {
    let rpcResp = null;
    let roundtripMs = 0;

    if (transportModeSelect.value === "proxy") {
      const res = await fetch("/api/proxy/rpc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target, payload: rpcPayload }),
      });
      const wrapper = await res.json();
      if (!wrapper.ok) throw new Error(wrapper.error || "Erreur RPC Proxy");
      rpcResp = wrapper.rpc_response;
      roundtripMs = wrapper.roundtrip_ms || 0;
    } else {
      const t0 = performance.now();
      const res = await fetch(`${target}/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(rpcPayload),
      });
      rpcResp = await res.json();
      roundtripMs = Math.round(performance.now() - t0);
    }

    lastRpcResponse = rpcResp;
    rpcResponsePre.textContent = JSON.stringify(rpcResp, null, 2);

    if (rpcResp.error) {
      throw new Error(`RPC Error ${rpcResp.error.code}: ${rpcResp.error.message}`);
    }

    const extracted = extractTextAndTelemetryFromA2AResult(rpcResp.result || {});
    updateAgentBubbleWithResponse(loadingBubble, extracted.text, extracted.metadata, roundtripMs);
    renderTelemetryPanel(extracted.metadata, roundtripMs);
  } catch (err) {
    loadingBubble.innerHTML = `<div class="msg-bubble" style="border-color: var(--accent-rose); color: #fda4af;">❌ <strong>Erreur A2A :</strong> ${escapeHtml(err.message)}</div>`;
  } finally {
    sendBtn.disabled = false;
    promptInput.focus();
  }
}

/**
 * Universal extractor supporting both A2A `Task` (status.message.parts + artifacts)
 * and direct A2A `Message` responses from any A2A server implementation.
 */
function extractTextAndTelemetryFromA2AResult(result) {
  let textParts = [];
  let metadata = result.metadata || {};

  // 1. Check status.message.parts
  const statusMsg = (result.status && result.status.message) || {};
  if (Array.isArray(statusMsg.parts)) {
    for (const p of statusMsg.parts) {
      if ((p.kind === "text" || p.type === "text") && p.text) {
        textParts.push(p.text);
      } else if ((p.kind === "data" || p.type === "data") && p.data) {
        metadata = Object.assign({}, metadata, p.data);
      }
    }
  }

  // 2. Check direct result.parts (if server returned a Message object directly)
  if (textParts.length === 0 && Array.isArray(result.parts)) {
    for (const p of result.parts) {
      if ((p.kind === "text" || p.type === "text") && p.text) {
        textParts.push(p.text);
      } else if ((p.kind === "data" || p.type === "data") && p.data) {
        metadata = Object.assign({}, metadata, p.data);
      }
    }
  }

  // 3. Check result.artifacts
  if (Array.isArray(result.artifacts)) {
    for (const art of result.artifacts) {
      if (Array.isArray(art.parts)) {
        for (const p of art.parts) {
          if (textParts.length === 0 && (p.kind === "text" || p.type === "text") && p.text) {
            textParts.push(p.text);
          } else if ((p.kind === "data" || p.type === "data") && p.data) {
            metadata = Object.assign({}, metadata, p.data);
          }
        }
      }
    }
  }

  const finalText = textParts.join("\n\n").trim() || JSON.stringify(result, null, 2);
  return { text: finalText, metadata };
}

function appendUserBubble(text) {
  const welcome = chatMessages.querySelector(".welcome-banner");
  if (welcome) welcome.remove();

  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendAgentLoadingBubble(target, method) {
  const row = document.createElement("div");
  row.className = "msg-row agent";
  row.innerHTML = `
    <div class="msg-bubble">⏳ Délibération A2A en cours sur <code>${escapeHtml(target)}</code> via <code>${escapeHtml(method)}</code>...</div>
  `;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return row;
}

function updateAgentBubbleWithResponse(row, text, meta, roundtripMs) {
  const cat = meta.routed_category || "A2A_GENERIC";
  const agentName = meta.adk_agent || "remote_a2a_agent";
  const latSec = meta.latency_seconds ? `${meta.latency_seconds}s` : `${(roundtripMs / 1000).toFixed(2)}s`;
  const grounded = meta.grounding_applied ? "🌐 Grounded (googleSearch)" : "⚡ Local Parametric";
  const jtmsVerified = typeof meta.jtms_verified_nodes !== "undefined" ? `JTMS: ${meta.jtms_verified_nodes} Verified` : "";
  const reflLevel = meta.reflection_level || "NONE";
  const passesCount = meta.passes_executed || 1;

  row.innerHTML = `
    <div class="msg-bubble">${escapeHtml(text)}</div>
    <div class="msg-meta-bar">
      <span class="meta-tag" style="color: var(--accent-blue); font-weight: 700;">${escapeHtml(cat)}</span>
      <span class="meta-tag">🤖 ${escapeHtml(agentName)}</span>
      <span class="meta-tag" style="color: ${reflLevel !== "NONE" ? "#a78bfa" : "var(--text-secondary)"}; font-weight: 600;">🧠 Réflexion: ${escapeHtml(reflLevel)} (${passesCount} passe${passesCount > 1 ? "s" : ""})</span>
      <span class="meta-tag">⏱️ ${escapeHtml(latSec)}</span>
      <span class="meta-tag">${escapeHtml(grounded)}</span>
      ${jtmsVerified ? `<span class="meta-tag" style="color: var(--accent-emerald);">✔️ ${escapeHtml(jtmsVerified)}</span>` : ""}
    </div>
  `;

  row.querySelector(".msg-bubble").addEventListener("click", () => {
    renderTelemetryPanel(meta, roundtripMs);
  });

  // Scroll smoothly so the beginning of the response is visible and the user can read top-to-bottom
  row.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderTelemetryPanel(meta, roundtripMs) {
  if (!meta || Object.keys(meta).length === 0) {
    telemetryContainer.innerHTML = `
      <div class="empty-hint">Réponse A2A standard reçue (${roundtripMs} ms). Ce serveur n'a pas attaché d'artefact télémétrique MoA/JTMS. Consultez l'onglet JSON-RPC 2.0.</div>
    `;
    return;
  }

  const bb = meta.blackboard_summary || {};
  const jtms = bb.jtms_summary || {};
  const nodesMap = jtms.nodes || {};
  const nodeEntries = Object.values(nodesMap);
  const reflReport = meta.reflection_report || {};
  const passLogs = Array.isArray(reflReport.pass_logs) ? reflReport.pass_logs : [];

  const nodesHtml = nodeEntries
    .map(
      (n) => `
      <div class="jtms-node-card">
        <div class="jtms-node-header">
          <span>${escapeHtml(n.node_id)} [${escapeHtml(n.gate_type)}]</span>
          <span class="status-verified">${escapeHtml((n.status || "").toUpperCase())} · ${Math.round((n.belief_score || 0) * 100)}%</span>
        </div>
        <div style="color: var(--text-secondary); margin-bottom: 4px;">${escapeHtml(n.label || "")}</div>
        ${
          Array.isArray(n.evidence_logs) && n.evidence_logs.length > 0
            ? `<div style="font-size: 11px; color: var(--accent-blue); margin-top: 4px; white-space: pre-wrap;">🔎 Preuve : ${escapeHtml(n.evidence_logs[0])}</div>`
            : ""
        }
      </div>
    `
    )
    .join("");

  const passLogsHtml = passLogs
    .map(
      (p) => `
      <div class="jtms-node-card" style="border-left: 3px solid #a78bfa;">
        <div class="jtms-node-header">
          <span>Passe #${escapeHtml(String(p.pass_index || 1))} · ${escapeHtml(p.role || "")}</span>
          <span class="status-verified" style="color: #c4b5fd;">${escapeHtml(p.model || "ADK")} · ${escapeHtml(p.status || "OK")}</span>
        </div>
        <div style="font-size: 11px; color: var(--text-secondary);">Agent ADK : <code>${escapeHtml(p.agent || "N/A")}</code></div>
      </div>
    `
    )
    .join("");

  telemetryContainer.innerHTML = `
    <div class="telemetry-grid">
      <div class="metric-box">
        <div class="label">Catégorie Routée</div>
        <div class="val">${escapeHtml(meta.routed_category || "N/A")}</div>
      </div>
      <div class="metric-box">
        <div class="label">Niveau Réflexion</div>
        <div class="val" style="color: #a78bfa;">${escapeHtml(meta.reflection_level || "NONE")} (${escapeHtml(String(meta.passes_executed || 1))} passe${(meta.passes_executed || 1) > 1 ? "s" : ""})</div>
      </div>
      <div class="metric-box">
        <div class="label">Agent ADK</div>
        <div class="val" style="font-size: 11.5px;">${escapeHtml(meta.adk_agent || "N/A")}</div>
      </div>
      <div class="metric-box">
        <div class="label">Modèle Local</div>
        <div class="val">${escapeHtml(meta.agent_model || "qwen2.5:3b")}</div>
      </div>
      <div class="metric-box">
        <div class="label">Latence Totale</div>
        <div class="val">${meta.latency_seconds !== undefined ? meta.latency_seconds + " s" : roundtripMs + " ms"}</div>
      </div>
      <div class="metric-box">
        <div class="label">Grounding Search</div>
        <div class="val" style="color: ${meta.grounding_applied ? "var(--accent-emerald)" : "var(--text-secondary)"};">
          ${meta.grounding_applied ? "ACTIVÉ" : "NON REQUIS"}
        </div>
      </div>
    </div>

    ${
      passLogsHtml
        ? `
      <div class="panel-card" style="margin-top: 10px; border-left: 3px solid #a78bfa;">
        <div class="panel-header">
          <h2>🧠 Passes de Réflexion ADK (${escapeHtml(meta.reflection_level || "NONE")})</h2>
          <span class="pill">${escapeHtml(String(reflReport.reflection_latency_ms || 0))} ms</span>
        </div>
        ${passLogsHtml}
      </div>
    `
        : ""
    }

    ${
      meta.adk_sandbox_calc && meta.adk_sandbox_calc.generated_code
        ? `
      <div class="panel-card" style="margin-top: 10px; border-left: 3px solid var(--accent-emerald);">
        <div class="panel-header">
          <h2>🧪 Sandbox ADK Code-as-Calculation</h2>
          <span class="pill">${meta.adk_sandbox_calc.latency_ms || 0} ms · ${meta.adk_sandbox_calc.attempts || 1} essai(s)</span>
        </div>
        <div style="font-size: 11px; color: var(--accent-blue); margin-bottom: 6px; font-family: var(--font-mono);">
          Agent: ${escapeHtml(meta.adk_sandbox_calc.adk_agent || "adk_sandbox_code_generator")} · AST Verified
        </div>
        <pre class="code-viewer" style="max-height: 200px; margin-bottom: 8px;">${escapeHtml(meta.adk_sandbox_calc.generated_code)}</pre>
        <div style="font-size: 11px; font-weight: 700; color: var(--accent-emerald); margin-bottom: 4px;">Sortie Exacte Sandbox (stdout) :</div>
        <pre class="code-viewer" style="max-height: 160px; color: #6ee7b7;">${escapeHtml(meta.adk_sandbox_calc.stdout || "")}</pre>
      </div>
    `
        : ""
    }

    ${
      meta.grounding_applied && meta.grounding_evidence_preview
        ? `
      <div class="panel-card" style="margin-top: 10px;">
        <div class="panel-header"><h2>🌐 Preuve Grounding (googleSearch)</h2></div>
        <div style="font-size: 11.5px; color: var(--text-secondary); font-family: var(--font-mono); white-space: pre-wrap;">
          ${escapeHtml(meta.grounding_evidence_preview)}
        </div>
      </div>
    `
        : ""
    }

    <div class="panel-card" style="margin-top: 10px;">
      <div class="panel-header">
        <h2>🕸️ Graphe Épistémique DisjunctiveJTMS</h2>
        <span class="pill">${jtms.verified_count || 0}/${jtms.total_nodes || 0} Vérifiés</span>
      </div>
      ${nodesHtml || '<div class="empty-hint">Aucun nœud JTMS exposé.</div>'}
    </div>
  `;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Auto-discover default endpoint on load
window.addEventListener("DOMContentLoaded", () => {
  discoverAgentCard();
});
