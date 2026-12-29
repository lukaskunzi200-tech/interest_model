import ast
import json
from pathlib import Path


def test_notebook_code_cells_parse():
    notebook = json.loads((Path(__file__).resolve().parents[1]/"Zinsmodell.ipynb").read_text())
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]),filename=f"Notebook cell {i}")
