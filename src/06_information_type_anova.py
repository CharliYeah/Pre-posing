"""Stage 06: 2 x 4 factorial ANOVA, information-type descriptives, and post-hoc tests."""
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
    dvs = ["PR", "BN", "AR"]
    lab = base.CONSTRUCT_LABELS

    means = {dv: clean.groupby("info_type", observed=False)[dv].agg(["mean", "std"]) for dv in dvs}
    rows_a = []
    for info in base.INFO_ORDER:
        row = [base.INFO_LABELS[info]]
        for dv in dvs:
            m, s = means[dv].loc[info, "mean"], means[dv].loc[info, "std"]
            row.append(f"{m:.2f} ({s:.2f})")
        rows_a.append(row)
    t8a = ("Table 8a. PR/BN/AR by information type, M (SD)",
           ["Information type", lab["PR"], lab["BN"], lab["AR"]], rows_a)

    rows_b = []
    for dv in dvs:
        aov = base.factorial_anova(clean, dv)
        info_effect = next(row for row in aov if row["term"] == "Information type")
        sig = [x for x in base.posthoc_bonferroni(clean, dv) if x["p_adj"] < 0.05]
        note = "; ".join(f"{x['pair']} (d={x['diff']:.2f}, {base.fmt_p(x['p_adj'])})" for x in sig) or "no significant pairs"
        rows_b.append([lab[dv], f"{info_effect['F']:.2f}", f"{info_effect['df1']}, {info_effect['df2']}",
                       base.fmt_p(info_effect["p"]), f"{info_effect['partial_eta2']:.3f}", note])
    t8b = ("Table 8b. Information-type main effect in the 2 x 4 factorial ANOVA",
           ["Outcome", "F", "df", "p", "partial eta2", "Bonferroni sig. pairs"], rows_b)

    rows_c = []
    for dv in dvs:
        for row in base.factorial_anova(clean, dv):
            rows_c.append([lab[dv], row["term"], f"{row['F']:.2f}", f"{row['df1']}, {row['df2']}",
                           base.fmt_p(row["p"]), f"{row['partial_eta2']:.3f}"])
    t8c = ("Table 8c. Full 2 x 4 factorial ANOVA",
           ["Outcome", "Effect", "F", "df", "p", "partial eta2"], rows_c)

    out = base.OUT_DIR / "06_information_type_anova.xlsx"
    base.write_tables_xlsx(out, [t8a, t8b, t8c])
    print(f"[06] information-type ANOVA done (N = {len(clean)})")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
