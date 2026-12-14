"""Rebuild a submission variant from the 88.4 base code and a set of patches.

    python compose.py OUT_DIR patch1,patch2,...

Each patch is plain Python appended to the base solution_pipeline.py (later definitions and
subclasses override earlier ones), always in the fixed ORDER below. The model files are taken
from ../solution/pipeline_data (identical to the 88.4 base package). Zip the contents of OUT_DIR
(solution_pipeline.py and pipeline_data/ at the root of the zip) to get an uploadable package.

Example - the final submission (88.6):   python compose.py build/final softvote
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["kw15", "ts35", "evb075", "legtype", "softvote", "softleg"]

out = Path(sys.argv[1])
names = sorted([p for p in sys.argv[2].split(",") if p], key=ORDER.index)
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(HERE.parent / "solution" / "pipeline_data", out / "pipeline_data",
                ignore=shutil.ignore_patterns("__pycache__"))
code = (HERE / "base_solution_pipeline.py").read_text()
if "kw15" in names:
    marker = "Third-party runtime libraries:"
    note = ("The decisive-word table pipeline_data/type_words.npz is computed from scratch from the supplied\n"
            "training albums (word / story-type log-odds); no external data is used.\n\n")
    assert marker in code
    code = code.replace(marker, note + marker, 1)
    shutil.copy(HERE / "assets" / "type_words.npz", out / "pipeline_data" / "type_words.npz")
for name in names:
    code += (HERE / "patches" / f"{name}.py").read_text()
(out / "solution_pipeline.py").write_text(code)
print("composed", out, names)
