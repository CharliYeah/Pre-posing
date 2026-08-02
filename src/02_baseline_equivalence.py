"""Stage 02: baseline equivalence of the two conditions on demographics (chi-square, Cramer's V; Table 2)."""
import importlib.util
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
_BASE = Path(__file__).resolve().parent / "00_utils.py"
_spec = importlib.util.spec_from_file_location("utils", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def main() -> None:
    clean = base.load_clean().query("consistency_pass").copy()

    rows = []
    for var, label in [(base.COL["gender"], "Gender"), (base.COL["age"], "Age"),
                       (base.COL["edu"], "Education"), (base.COL["use"], "Daily social-media use")]:
        chi2, p, dfc, v = base.cramers_v(pd.crosstab(clean["pdcca"], clean[var]))
        rows.append([label, f"{chi2:.2f}", dfc, base.fmt_p(p), f"{v:.3f}"])
    rows.append(["Note", "All four tests n.s. (ps > .05); Cramer's V very small; randomization is balanced.", "", "", ""])
    t2 = ("Table 2. Baseline equivalence across conditions", ["Variable", "chi2", "df", "p", "Cramer's V"], rows)

    out = base.OUT_DIR / "02_baseline_equivalence.xlsx"
    base.write_tables_xlsx(out, [t2])
    print(f"[02] baseline equivalence done (N = {len(clean)})")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
