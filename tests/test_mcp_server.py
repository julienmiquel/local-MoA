"""
Unit Tests for Google ADK Local LLM MCP (Model Context Protocol) Server.
-------------------------------------------------------------------------
"""

import asyncio
import unittest

from local_llm_adk.mcp_server import create_adk_mcp_server


class TestMcpServer(unittest.TestCase):
    def setUp(self):
        self.server = create_adk_mcp_server()

    def test_list_tools(self):
        async def run_test():
            tools = await self.server.list_tools()
            tool_names = [t.name for t in tools]
            self.assertIn("run_adk_local_deliberation", tool_names)
            self.assertIn("send_a2a_agent_message", tool_names)
            self.assertIn("list_local_llm_nodes", tool_names)
            self.assertIn("get_opentelemetry_report", tool_names)

        asyncio.run(run_test())

    def test_list_resources_and_prompts(self):
        async def run_test():
            res_list = await self.server.list_resources()
            uris = [str(r.uri) for r in res_list]
            self.assertIn("local-llm://reports/latest", uris)
            self.assertIn("local-llm://a2a/log", uris)
            self.assertIn("local-llm://telemetry/latest", uris)

            p_list = await self.server.list_prompts()
            p_names = [p.name for p in p_list]
            self.assertIn("multi_agent_consensus_deliberation", p_names)

        asyncio.run(run_test())

    def test_call_tool_deliberation_and_a2a(self):
        async def run_test():
            # 1. Test list_local_llm_nodes
            list_res = await self.server.call_tool("list_local_llm_nodes", {"nodes_count": 3})
            self.assertIn("Roster des Nœuds Locaux", list_res.content[0].text)

            # 2. Test send_a2a_agent_message
            a2a_res = await self.server.call_tool(
                "send_a2a_agent_message",
                {
                    "sender_id": "node_1",
                    "recipient_id": "node_2",
                    "action": "query",
                    "content": "As-tu évalué les temps de latence ?",
                },
            )
            self.assertIn("Message A2A", a2a_res.content[0].text)

            # 3. Test run_adk_local_deliberation with 2 nodes
            delib_res = await self.server.call_tool(
                "run_adk_local_deliberation",
                {
                    "query": "Comment structurer un pipeline ?",
                    "nodes_count": 2,
                    "backend": "emulated",
                },
            )
            self.assertIn("Résultat Final", delib_res.content[0].text)

            # 4. Test reading A2A resource
            a2a_log = await self.server.read_resource("local-llm://a2a/log")
            self.assertIsNotNone(a2a_log)

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
