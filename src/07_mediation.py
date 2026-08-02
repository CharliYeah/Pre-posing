"""Stage 07: PR -> AR -> strategy mediation.

The strategy outcome is collapsed to three ordered levels (post as-is < adjusted
[restrict/edit/ephemeral] < abstain) and modelled with ordinal logistic regression
(Iacobucci, 2012). The indirect effect uses a KHB
decomposition on the log-odds scale (Karlson, Holm & Breen, 2012) with a bootstrap CI; a
multinomial logit (no ordering assumption) is reported as a robustness check.
"""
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

    h2 = base.h2_ordinal(clean)
    excl0 = "excludes 0" if (h2["indirect"][1] > 0 or h2["indirect"][2] < 0) else "includes 0"
    rows9 = [
        ["a: PR -> AR (standardized OLS)", f"{h2['a']:.3f}", "-", "-"],
        ["b: AR -> strategy (log-odds)", f"{h2['b'][0]:.3f}", f"OR = {h2['b'][1]:.2f}", base.fmt_p(h2["b"][2])],
        ["c': PR -> strategy, direct (log-odds)", f"{h2['cprime'][0]:.3f}", f"OR = {h2['cprime'][1]:.2f}", base.fmt_p(h2["cprime"][2])],
        ["c: PR -> strategy, total (log-odds)", f"{h2['total'][0]:.3f}", f"OR = {h2['total'][1]:.2f}", base.fmt_p(h2["total"][2])],
        ["Indirect (KHB, log-odds)", f"{h2['indirect'][0]:.3f}", base.fmt_ci(h2["indirect"][1], h2["indirect"][2]), excl0],
    ]
    t9 = ("Table 9. PR -> AR -> strategy mediation path", ["Path", "Coef.", "OR / 95% CI", "p / verdict"], rows9)

    behavioral, _n = base.extended_behavioral_model(clean)
    rows9b = [[r["term"], f"{r['coef']:.3f}", f"{r['OR']:.3f}",
               f"[{r['CI_low']:.3f}, {r['CI_high']:.3f}]", base.fmt_p(r["p"])]
              for _, r in behavioral.iterrows()]
    t9b = ("Table 9b. Extended ordinal behavioral model",
           ["Predictor", "Coef.", "OR", "95% CI", "p"], rows9b)

    distribution = clean[base.COL["strategy"]].value_counts()
    rows9c = [[base.STRATEGY_LABELS[category], int(distribution.get(category, 0)),
               f"{distribution.get(category, 0) / len(clean) * 100:.1f}%"]
              for category in base.STRATEGY_ORDER]
    t9c = ("Table 9c. Observed strategy distribution", ["Strategy", "n", "%"], rows9c)

    ml, _n = base.multinomial_logit(clean)
    rows10 = [[r["strategy"], r["predictor"], f"{r['OR']:.3f}", f"[{r['CI_low']:.3f}, {r['CI_high']:.3f}]", base.fmt_p(r["p"])]
              for _, r in ml.iterrows()]
    t10 = ("Table 10. Multinomial logit for strategy choice (ref.: post as-is; robustness)",
           ["Strategy", "Predictor", "OR", "95% CI", "p"], rows10)

    out = base.OUT_DIR / "07_mediation.xlsx"
    base.write_tables_xlsx(out, [t9, t9b, t9c, t10])
    print(f"[07] mediation done with {h2['boot_ok']} bootstrap resamples: KHB indirect = "
          f"{h2['indirect'][0]:.3f}, {base.fmt_ci(h2['indirect'][1], h2['indirect'][2])} ({excl0})")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
