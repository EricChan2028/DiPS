"""Build the camera-ready table bodies from the submitted ones with minimal changes.

The submitted rows are kept verbatim, so that their bootstrap bounds stay those
the reviewers saw (rerunning make_tables with the current NumPy moves two
bootstrap bounds by 0.01-0.02, because Generator streams are not stable across
NumPy versions). Only two things change:
  * Soft global - Top-3: win/tie/loss 5/11/5 -> 5/12/4 (float-residue fix,
    see make_tables_cr.py);
  * two Shapley rows are appended, taken from numbers_cr.json written by
    make_tables_cr.py.

Usage: python patch_tables_cr.py <submitted_generated_dir> <camera_ready_generated_dir>
"""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
num = json.loads((dst / "numbers.json").read_text(encoding="utf-8"))
(dst / "numbers_cr.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
for name in ["tab_main_rows.tex", "tab_pershare_rows.tex", "tab_noise_rows.tex", "numbers.json"]:
    shutil.copyfile(src / name, dst / name)


def s(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.2f}"


rows = (src / "tab_factorial_rows.tex").read_text(encoding="utf-8").splitlines()
out = []
for r in rows:
    if r.startswith("Soft global $-$ Top-3"):
        assert " 5/11/5 " in r, r
        r = r.replace(" 5/11/5 ", " 5/12/4 ")
    out.append(r)
out.append("\\midrule")
for lab in ["Shapley: count raw", "Shapley: widen scope"]:
    c = num["shapley"][lab]["completion"]
    rel = num["shapley"][lab]["relational"]
    out.append(f"{lab} & {s(c['mean'])} & [{s(c['lo'])}, {s(c['hi'])}] & [{s(c['blo'])}, {s(c['bhi'])}]"
               f" & {s(c['dz'])} & {c['win']}/{c['tie']}/{c['loss']} & {s(rel['mean'])} \\\\")
(dst / "tab_factorial_rows.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
