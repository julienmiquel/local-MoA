# 🧰 Multi-MCP Explorer Studio (`_version/mcp_ui`)

Interface graphique Web simple et universelle permettant d'interroger **une liste de serveurs MCP** (tant en transport **HTTP JSON-RPC 2.0** qu'en transport **Stdio subprocess**).

## 🚀 Démarrage Rapide

1. **(Optionnel) Lancer le serveur MCP HTTP de `_version/v1` sur le port 8005** :
   ```bash
   ../v1/run_mcp.sh --http --port 8005
   ```
   *(Note : Même si le démon HTTP n'est pas démarré, `mcp_ui` sait également interroger `_version/v1/run_mcp.sh --stdio` et `server_mcp.py` directement en Stdio !)*

2. **Lancer l'interface graphique Multi-MCP Studio (port 8091 par défaut)** :
   ```bash
   ./run_mcp_ui.sh --port 8091
   ```

3. Ouvrir **[http://127.0.0.1:8091](http://127.0.0.1:8091)** dans votre navigateur.
