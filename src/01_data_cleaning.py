"""Stage 01: careless-response screening (Meade & Craig, 2012) and sample demographics (Table 1)."""
import importlib.util
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
_BASE = Path(__file__).resolve().parent / "00_utils.py"
_spec = importlib.util.spec_from_file_location("utils", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def main() -> None:
    df = base.load_clean()
    clean = df[df["consistency_pass"]].copy()
    n_total, n_clean = len(df), len(clean)

    rows = []
    for var, label in [(base.COL["gender"], "Gender"), (base.COL["age"], "Age"),
                       (base.COL["edu"], "Education"), (base.COL["use"], "Daily social-media use")]:
        for cat, k in clean[var].value_counts(dropna=False).items():
            rows.append([label, cat, int(k), f"{k / n_clean * 100:.1f}%"])
    t1 = (f"Table 1. Sample demographics (N = {n_clean})", ["Variable", "Category", "n", "%"], rows)

    out = base.OUT_DIR / "01_sample_demographics.xlsx"
    base.write_tables_xlsx(out, [t1])
    print(f"[01] collected {n_total}, dropped {n_total - n_clean} careless, analysis N = {n_clean}")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
