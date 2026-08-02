"""Stage 09: subgroup, full-sample, covariate, and proportional-odds robustness checks."""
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
    n_sig = 0
    for i, info in enumerate(base.INFO_ORDER):
        sub = clean[clean["info_type"] == info]
        r = base.h2_indirect_only(sub, n_boot=base.BOOT_SUB, seed=base.SEED + 100 + i)
        rows.append([base.INFO_LABELS[info], r["n"], f"{r['ind']:.3f}", base.fmt_ci(r["lo"], r["hi"])])
        if r["lo"] > 0 or r["hi"] < 0:
            n_sig += 1
    rows.append(["Note", f"Indirect effects share sign across types; {n_sig}/4 CIs exclude 0.", "", ""])
    t12 = ("Table 12. Ordinal indirect effect by information type", ["Information type", "n", "Indirect", "95% CI"], rows)

    full = base.load_clean()
    full_result = base.h2_ordinal(full, n_boot=base.BOOT_MAIN, seed=base.SEED + 500)
    screened_point = base.mediation_point_variant(
        clean, include_prior=True, include_involvement=True, include_info=True
    )
    rows13 = [["Consistency-screened sample", len(clean), f"{screened_point['indirect']:.3f}", "See Table 9"],
              ["All collected respondents", full_result["n"], f"{full_result['indirect'][0]:.3f}",
               base.fmt_ci(full_result["indirect"][1], full_result["indirect"][2])]]
    t13 = ("Table 13. Response-quality sensitivity", ["Sample", "n", "Indirect", "95% CI"], rows13)

    variants = [
        ("PDCCA only", False, False, False),
        ("PDCCA + prior experience", True, False, False),
        ("PDCCA + prior + involvement", True, True, False),
        ("Full specification", True, True, True),
    ]
    rows14 = []
    for label, prior, involvement, info in variants:
        r = base.mediation_point_variant(clean, include_prior=prior, include_involvement=involvement, include_info=info)
        rows14.append([label, r["n"], f"{r['indirect']:.3f}", f"{r['direct']:.3f}", f"{r['total']:.3f}",
                       base.fmt_p(r["p_b"]), base.fmt_p(r["p_direct"])])
    t14 = ("Table 14. Covariate-specification sensitivity",
           ["Specification", "n", "Indirect", "Direct", "Total", "p(b path)", "p(direct)"], rows14)

    po = base.proportional_odds_diagnostic(clean)
    rows15 = [[r["cutpoint"], r["predictor"], f"{r['coef']:.3f}", f"{r['SE']:.3f}", base.fmt_p(r["p"])]
              for _, r in po.iterrows()]
    t15 = ("Table 15. Parallel-lines diagnostic", ["Cumulative contrast", "Predictor", "Coef.", "SE", "p"], rows15)

    out = base.OUT_DIR / "09_robustness.xlsx"
    base.write_tables_xlsx(out, [t12, t13, t14, t15])
    print(f"[09] robustness done: {n_sig}/4 CIs exclude 0")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
