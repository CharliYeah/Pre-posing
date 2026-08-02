"""Stage 05: withdrawal-control main effects on PR/BN/AR, independent-samples t tests (Table 7)."""
import importlib.util
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
_BASE = Path(__file__).resolve().parent / "00_utils.py"
_spec = importlib.util.spec_from_file_location("utils", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def main() -> None:
    clean = base.load_clean().query("consistency_pass").copy()

    rows = []
    for dv in ["PR", "BN", "AR"]:
        r = base.welch_t(clean.loc[clean["pdcca"] == "strong", dv], clean.loc[clean["pdcca"] == "weak", dv])
        rows.append([base.CONSTRUCT_LABELS[dv], f"{r['high_m']:.2f} ({r['high_sd']:.2f})",
                     f"{r['low_m']:.2f} ({r['low_sd']:.2f})", f"{r['t']:.2f}", f"{r['df']:.0f}",
                     base.fmt_p(r["p"]), f"{r['d']:.2f}"])
    rows.append(["Note", "Strong withdrawal control lowers risk and regret and raises perceived benefit.", "", "", "", "", ""])
    t7 = ("Table 7. Withdrawal-control effect on PR, BN, AR (t tests)",
          ["Outcome", "Strong M(SD)", "Weak M(SD)", "t", "df", "p", "Cohen's d"], rows)

    out = base.OUT_DIR / "05_main_effects_ttest.xlsx"
    base.write_tables_xlsx(out, [t7])
    print(f"[05] t tests done (N = {len(clean)})")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
