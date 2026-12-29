"""python -m agents  -> writes docs/agent_graph.md (the graph as a Mermaid diagram)."""
from pathlib import Path

from agents.graph import mermaid

Path("docs").mkdir(exist_ok=True)
Path("docs/agent_graph.md").write_text("# Agent graph\n\n```mermaid\n" + mermaid() + "\n```\n", encoding="utf-8")
print("wrote docs/agent_graph.md")
