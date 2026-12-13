import nbformat as nbf
from nbclient import NotebookClient
from config import ROOT
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("# What makes a movie successful?\nPre-release prediction with two CatBoost models. This notebook runs the project's scripts and shows their outputs."),
    code("import sys, json; sys.path.insert(0,'../src')\nimport pandas as pd\nfrom IPython.display import Image, display\nfrom config import *\nimport stage1_inspect")]
def step(title, note, src): cells.extend([md(f"## {title}\n{note}"), code(src)])
def figs(prefix): return f"\nfor f in sorted(FIGS.glob('{prefix}*.png')): display(Image(str(f), width=750))"
step("Cleaning","Zeros and values under $10,000 are treated as missing.","import data; data.main()")
step("Exploration","Outcome charts use the training period only.","import eda; eda.main()"+figs("0[1-7]"))
step("Features, split, tuning and evaluation","Features come from `src/features.py`, shared with the app.","import train; train.main()"+figs("08"))
step("SHAP","Computed on the test period. These are associations, not causes.","import explain; explain.main()"+figs("09")+figs("10"))
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=900, resources={"metadata":{"path":str(ROOT/"notebooks")}}).execute()
nbf.write(nb, ROOT/"notebooks/movie_success.ipynb"); print("notebook executed")
