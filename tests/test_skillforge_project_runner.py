import shutil
import tempfile
import unittest
from pathlib import Path

from local_llm_adk.skillforge_moa.project_runner import (
    detect_project_kinds,
    parse_files_from_response,
    run_project_dir,
    safe_join,
    verify_response_execution,
    write_files,
)

HAS_NODE = shutil.which("node") is not None


def _rustc_available() -> bool:
    try:
        from local_llm_adk.skillforge_moa.project_runner import _rustc_bin
        return bool(_rustc_bin())
    except Exception:
        return False


class ProjectRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sf_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_safe_join_refuses_escape(self):
        with self.assertRaises(ValueError):
            safe_join(self.tmp, "../x.py")
        with self.assertRaises(ValueError):
            safe_join(self.tmp, "/etc/passwd")
        with self.assertRaises(ValueError):
            safe_join(self.tmp, "./../x.py")
        self.assertEqual(safe_join(self.tmp, "./src/a.py"), (self.tmp / "src/a.py").resolve())

    def test_python_project_with_tests(self):
        write_files(self.tmp, {
            "calc.py": "def add(a, b):\n    return a + b\n",
            "test_calc.py": "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
                            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        })
        res = run_project_dir(self.tmp)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["results"]["python"]["stage"], "tests")

    def test_python_failing_test_is_reported(self):
        write_files(self.tmp, {
            "calc.py": "def add(a, b):\n    return a - b\n",
            "test_calc.py": "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
                            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        })
        res = run_project_dir(self.tmp)
        self.assertFalse(res["ok"])
        self.assertIn("python", res["error"])

    @unittest.skipUnless(HAS_NODE, "node absent")
    def test_node_project_entry(self):
        write_files(self.tmp, {
            "lib.js": "module.exports = { twice: (x) => 2 * x };\n",
            "index.js": "const assert = require('node:assert/strict');\nconst { twice } = require('./lib');\n"
                        "assert.equal(twice(4), 8);\n",
        })
        res = run_project_dir(self.tmp)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["kinds"], ["node"])

    @unittest.skipUnless(_rustc_available(), "rustc absent")
    def test_rust_multi_module(self):
        write_files(self.tmp, {
            "src/main.rs": "mod util;\nfn main() { assert_eq!(util::sq(3), 9); }\n"
                           "#[cfg(test)]\nmod tests { #[test] fn t() { assert_eq!(super::util::sq(2), 4); } }\n",
            "src/util.rs": "pub fn sq(x: i32) -> i32 { x * x }\n",
        })
        res = run_project_dir(self.tmp)
        self.assertTrue(res["ok"], res)

    @unittest.skipUnless(HAS_NODE, "node absent")
    def test_web_page_with_classic_scripts(self):
        write_files(self.tmp, {
            "index.html": "<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"style.css\"></head><body>"
                          "<canvas id=\"c\" width=\"200\" height=\"100\"></canvas>"
                          "<script src=\"js/state.js\"></script><script src=\"js/main.js\"></script></body></html>",
            "style.css": "body { margin: 0; }\n",
            "js/state.js": "const State = { x: 10 };\n",
            "js/main.js": "const c = document.getElementById('c').getContext('2d');\n"
                          "function frame() { c.fillStyle = '#123456'; c.fillRect(State.x, 10, 20, 20); State.x += 1; "
                          "requestAnimationFrame(frame); }\nrequestAnimationFrame(frame);\n",
        })
        self.assertIn("web", detect_project_kinds(self.tmp))
        self.assertNotIn("node", detect_project_kinds(self.tmp))  # scripts de navigateur exclus de Node
        res = run_project_dir(self.tmp)
        self.assertTrue(res["ok"], res)

    def test_web_page_module_script_and_missing_reference_rejected(self):
        write_files(self.tmp, {
            "index.html": "<html><body><script type=\"module\" src=\"main.js\"></script>"
                          "<link rel=\"stylesheet\" href=\"missing.css\"></body></html>",
            "main.js": "export const a = 1;\n",
        })
        res = run_project_dir(self.tmp, kinds=["web"])
        self.assertFalse(res["ok"])
        self.assertIn("references", res["results"]["web"]["stage"])

    def test_parse_files_from_response(self):
        text = ("Here is the project.\n\n### `src/app.py`\n```python\nprint('hi')\n```\n\n"
                "**tests/test_app.py**\n```python\nimport unittest\n```\n\n```python\nprint('no header')\n```\n")
        files = parse_files_from_response(text)
        self.assertEqual(sorted(files), ["src/app.py", "tests/test_app.py"])
        self.assertIn("print('hi')", files["src/app.py"])

    def test_verify_response_execution_project_mode(self):
        text = "### main.py\n```python\nassert 2 + 2 == 4\nprint('ok')\n```\n"
        ok, err, det = verify_response_execution(text)
        self.assertTrue(ok, err)
        self.assertEqual(det["mode"], "project")


if __name__ == "__main__":
    unittest.main()
