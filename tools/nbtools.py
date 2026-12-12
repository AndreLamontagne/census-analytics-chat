"""Small helpers used to adapt the class tutorial notebook (cell edits with checks)."""
import json
import uuid
from pathlib import Path

TUTORIAL = Path(r"C:\Users\andre\OneDrive\Desktop\Assignment 10\Canada_Qwen3_MCP_Agent_Tutorial.ipynb")   # the class tutorial


class NB:
    def __init__(self, path=TUTORIAL):
        self.nb = json.loads(Path(path).read_text(encoding="utf-8"))
        for c in self.nb["cells"]:                      # start from a clean copy: no old outputs
            if c["cell_type"] == "code":
                c["outputs"], c["execution_count"] = [], None
        self.cells = list(self.nb["cells"])             # fixed indices of the tutorial

    def src(self, i):
        return "".join(self.cells[i]["source"])

    def set(self, i, text):
        self.cells[i]["source"] = text.splitlines(keepends=True)

    def rep(self, i, old, new, count=1):
        s = self.src(i)
        assert s.count(old) == count, f"cell {i}: found {s.count(old)}x {old[:80]!r}"
        self.set(i, s.replace(old, new))

    def insert_after(self, i, text, kind="code"):
        cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        pos = self.nb["cells"].index(self.cells[i]) + 1
        self.nb["cells"].insert(pos, cell)

    def save(self, path):
        self.nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        Path(path).write_text(json.dumps(self.nb, ensure_ascii=False, indent=1), encoding="utf-8")
