# 🎨 A2A Protocol Studio (`_version/a2a_ui`)

Interface graphique Web universelle permettant de découvrir (`/.well-known/agent.json`), d'interroger (`message/send` & `tasks/send` JSON-RPC 2.0) et d'inspecter le livrable autonome **`_version/v1`** (`http://127.0.0.1:8000`) ou **n'importe quel autre service d'agent compatible avec le protocole A2A**.

## 🚀 Démarrage Rapide

1. **Démarrer le serveur A2A `_version/v1`** (dans un premier terminal) :
   ```bash
   ../v1/run_moa_a2a.sh --serve --port 8000
   ```

2. **Démarrer l'interface graphique A2A Studio** (dans un second terminal) :
   ```bash
   ./run_ui.sh --port 8090
   ```

3. Ouvrir **[http://127.0.0.1:8090](http://127.0.0.1:8090)** dans votre navigateur.

## 🔍 Fonctionnalités
- **Sélecteur dynamique d'URL A2A** : Interrogez `http://127.0.0.1:8000` (`_version/v1`), `http://127.0.0.1:8001`, ou tout serveur A2A distant.
- **Pont Proxy A2A Zéro-CORS intégré** (`/api/proxy/discover` & `/api/proxy/rpc`) : Permet d'interroger des serveurs A2A tiers même s'ils n'exposent pas d'en-têtes CORS navigateur.
- **Inspection temps réel MoA & DisjunctiveJTMS** : Visualisation de la catégorie sémantique routée, de l'agent Google ADK, des preuves `googleSearch` et du graphe de vérité `DisjunctiveJTMS`.
- **Inspecteur JSON-RPC 2.0 & Générateur cURL** : Copiez en un clic la requête JSON-RPC ou la commande `curl` équivalente.
