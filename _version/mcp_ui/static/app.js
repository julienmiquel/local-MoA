/**
 * Multi-MCP Explorer Studio — Client Logic
 */

const serverListEl = document.getElementById("serverList");
const serverCountBadge = document.getElementById("serverCountBadge");
const selectedServerTitle = document.getElementById("selectedServerTitle");
const selectedServerEndpoint = document.getElementById("selectedServerEndpoint");
const toolsCountBadge = document.getElementById("toolsCountBadge");
const toolsListEl = document.getElementById("toolsList");
const resourcesListEl = document.getElementById("resourcesList");

const activeToolTitle = document.getElementById("activeToolTitle");
const dynamicFieldsContainer = document.getElementById("dynamicFieldsContainer");
const toolCallForm = document.getElementById("toolCallForm");
const runToolBtn = document.getElementById("runToolBtn");
const prefillIssBtn = document.getElementById("prefillIssBtn");
const toolResultOutput = document.getElementById("toolResultOutput");
const rawMcpRpcViewer = document.getElementById("rawMcpRpcViewer");
const execTimingBadge = document.getElementById("execTimingBadge");
const refreshAllBtn = document.getElementById("refreshAllBtn");
const addServerForm = document.getElementById("addServerForm");

const ISS_QUESTION =
  "Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs.";

let mcpServers = [];
let activeServer = null;
let activeTool = null;

async function init() {
  const res = await fetch("/api/mcp/defaults");
  const data = await res.json();
  mcpServers = data.servers || [];
  renderServerList();
  if (mcpServers.length > 0) {
    selectServer(mcpServers[0]);
  }
}

function renderServerList() {
  serverCountBadge.textContent = String(mcpServers.length);
  serverListEl.innerHTML = mcpServers
    .map(
      (srv) => `
    <div class="server-card ${activeServer && activeServer.id === srv.id ? "active" : ""}" data-id="${srv.id}">
      <h3>${escapeHtml(srv.name)}</h3>
      <p>${escapeHtml(srv.description || "")}</p>
      <div class="server-meta">
        <span>[${escapeHtml(srv.transport.toUpperCase())}]</span>
        <span>${srv.tools ? srv.tools.length + " tools" : "Cliquer pour inspecter"}</span>
      </div>
    </div>
  `
    )
    .join("");

  serverListEl.querySelectorAll(".server-card").forEach((card) => {
    card.addEventListener("click", () => {
      const found = mcpServers.find((s) => s.id === card.dataset.id);
      if (found) selectServer(found);
    });
  });
}

async function selectServer(srv) {
  activeServer = srv;
  renderServerList();
  selectedServerTitle.textContent = srv.name;
  selectedServerEndpoint.textContent = `${srv.transport.toUpperCase()} -> ${srv.endpoint}`;
  toolsListEl.innerHTML = `<div class="empty-state">⏳ Découverte MCP (\`initialize\` + \`tools/list\`) en cours...</div>`;
  resourcesListEl.innerHTML = "";

  try {
    const res = await fetch("/api/mcp/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transport: srv.transport, endpoint: srv.endpoint }),
    });
    const info = await res.json();
    if (!info.ok) throw new Error(info.error || "Inspection échouée");

    srv.tools = info.tools || [];
    srv.resources = info.resources || [];
    renderServerList();
    renderToolsAndResources(srv);
  } catch (err) {
    toolsListEl.innerHTML = `<div class="empty-state" style="color: #fb7185;">❌ Erreur : ${escapeHtml(err.message)}</div>`;
  }
}

function renderToolsAndResources(srv) {
  const tools = srv.tools || [];
  toolsCountBadge.textContent = `${tools.length} tools`;

  if (tools.length === 0) {
    toolsListEl.innerHTML = `<div class="empty-state">Aucun outil exposé par ce serveur MCP.</div>`;
  } else {
    toolsListEl.innerHTML = tools
      .map(
        (t) => `
      <div class="tool-card ${activeTool && activeTool.name === t.name ? "active" : ""}" data-name="${escapeHtml(t.name)}">
        <h3>🔧 ${escapeHtml(t.name)}</h3>
        <p>${escapeHtml(t.description || "")}</p>
      </div>
    `
      )
      .join("");

    toolsListEl.querySelectorAll(".tool-card").forEach((el) => {
      el.addEventListener("click", () => {
        const t = tools.find((item) => item.name === el.dataset.name);
        if (t) selectTool(t);
      });
    });

    selectTool(tools[0]);
  }

  const resources = srv.resources || [];
  if (resources.length === 0) {
    resourcesListEl.innerHTML = `<div class="empty-state">Aucune ressource déclarée.</div>`;
  } else {
    resourcesListEl.innerHTML = resources
      .map(
        (r) => `
      <div class="resource-card" data-uri="${escapeHtml(r.uri)}">
        <strong style="font-size:12px; color: var(--accent);">${escapeHtml(r.name || r.uri)}</strong>
        <p style="font-size:11px; color: var(--text-muted);">${escapeHtml(r.uri)}</p>
      </div>
    `
      )
      .join("");

    resourcesListEl.querySelectorAll(".resource-card").forEach((el) => {
      el.addEventListener("click", () => readMcpResource(el.dataset.uri));
    });
  }
}

function selectTool(tool) {
  activeTool = tool;
  toolsListEl.querySelectorAll(".tool-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.name === tool.name);
  });

  activeToolTitle.textContent = `⚡ Outil : ${tool.name}`;
  runToolBtn.disabled = false;

  const schema = tool.inputSchema || {};
  const props = schema.properties || {};
  const keys = Object.keys(props);

  if (keys.length === 0) {
    dynamicFieldsContainer.innerHTML = `<div class="empty-state">Cet outil ne prend aucun argument requis. Cliquez directement sur Exécuter.</div>`;
    return;
  }

  dynamicFieldsContainer.innerHTML = keys
    .map((k) => {
      const prop = props[k];
      const isLongText = k === "prompt" || k === "query" || k === "content";
      return `
      <div>
        <label>${escapeHtml(k)} <span style="opacity:0.7;">(${escapeHtml(prop.type || "string")})</span></label>
        ${
          isLongText
            ? `<textarea name="${escapeHtml(k)}" rows="4" placeholder="${escapeHtml(prop.description || "")}">${escapeHtml(prop.default || "")}</textarea>`
            : `<input type="text" name="${escapeHtml(k)}" value="${escapeHtml(prop.default !== undefined ? String(prop.default) : "")}" placeholder="${escapeHtml(prop.description || "")}" />`
        }
      </div>
    `;
    })
    .join("");
}

prefillIssBtn.addEventListener("click", () => {
  if (!activeServer) return;
  const tools = activeServer.tools || [];
  const moaTool = tools.find((t) => t.name === "ask_moa_supreme" || t.name === "scientific_orbital_calculator" || t.name === "run_adk_local_deliberation");
  if (moaTool) {
    selectTool(moaTool);
  }
  const textarea = dynamicFieldsContainer.querySelector("textarea");
  if (textarea) {
    textarea.value = ISS_QUESTION;
  }
});

toolCallForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!activeServer || !activeTool) return;

  const args = {};
  const schemaProps = (activeTool.inputSchema && activeTool.inputSchema.properties) || {};
  dynamicFieldsContainer.querySelectorAll("input, textarea").forEach((inp) => {
    const k = inp.name;
    let val = inp.value;
    if (schemaProps[k] && schemaProps[k].type === "integer") {
      val = parseInt(val, 10) || 3;
    }
    args[k] = val;
  });

  const rpcPayload = {
    jsonrpc: "2.0",
    id: "call_" + Math.random().toString(36).substring(2, 9),
    method: "tools/call",
    params: {
      name: activeTool.name,
      arguments: args,
    },
  };

  runToolBtn.disabled = true;
  toolResultOutput.textContent = `⏳ Exécution de \`${activeTool.name}\` sur ${activeServer.name}...`;
  rawMcpRpcViewer.textContent = JSON.stringify(rpcPayload, null, 2);

  try {
    const res = await fetch("/api/mcp/rpc", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transport: activeServer.transport,
        endpoint: activeServer.endpoint,
        payload: rpcPayload,
      }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Erreur d'exécution MCP");

    execTimingBadge.textContent = `${data.roundtrip_ms} ms`;
    rawMcpRpcViewer.textContent = JSON.stringify(data.rpc_response, null, 2);

    const contentList = ((data.rpc_response || {}).result || {}).content || [];
    const textOut = contentList.map((c) => c.text || JSON.stringify(c)).join("\n\n");
    toolResultOutput.textContent = textOut || JSON.stringify(data.rpc_response, null, 2);
  } catch (err) {
    toolResultOutput.textContent = `❌ Erreur MCP : ${err.message}`;
  } finally {
    runToolBtn.disabled = false;
  }
});

async function readMcpResource(uri) {
  if (!activeServer) return;
  const rpcPayload = {
    jsonrpc: "2.0",
    id: "res_" + Math.random().toString(36).substring(2, 8),
    method: "resources/read",
    params: { uri },
  };
  toolResultOutput.textContent = `⏳ Lecture de la ressource \`${uri}\`...`;
  const res = await fetch("/api/mcp/rpc", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      transport: activeServer.transport,
      endpoint: activeServer.endpoint,
      payload: rpcPayload,
    }),
  });
  const data = await res.json();
  rawMcpRpcViewer.textContent = JSON.stringify(data.rpc_response, null, 2);
  const contents = ((data.rpc_response || {}).result || {}).contents || [];
  toolResultOutput.textContent = contents.map((c) => c.text).join("\n\n") || JSON.stringify(data.rpc_response, null, 2);
}

addServerForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const name = document.getElementById("newServerName").value.trim();
  const transport = document.getElementById("newServerTransport").value;
  const endpoint = document.getElementById("newServerEndpoint").value.trim();
  if (!name || !endpoint) return;

  const newSrv = {
    id: "custom_" + Date.now(),
    name,
    transport,
    endpoint,
    description: "Serveur MCP ajouté manuellement",
  };
  mcpServers.push(newSrv);
  document.getElementById("newServerName").value = "";
  document.getElementById("newServerEndpoint").value = "";
  selectServer(newSrv);
});

refreshAllBtn.addEventListener("click", () => {
  if (activeServer) selectServer(activeServer);
});

function escapeHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

window.addEventListener("DOMContentLoaded", init);
