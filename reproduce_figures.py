from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out = ROOT / f"reproduced_figures_{stamp}"
out.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [sys.executable, str(ROOT / "src/figures/make_figures.py"), str(out)],
    cwd=ROOT,
    check=True,
)
print(f"Figures written to {out}")
