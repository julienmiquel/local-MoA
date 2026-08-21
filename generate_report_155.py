import os
import sys
import json

from run_benchmark_top3_200 import generate_markdown_report, load_existing_results

data = load_existing_results()
print(f"Items loaded: {len(data.get('items', []))}")
generate_markdown_report(data)
