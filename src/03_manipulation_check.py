"""Stage 03: manipulation checks and ecological-validity indicators."""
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

    manip = [
        ("Deletion blocks further access", "mc1_num"),
        ("Content still spreads after deletion (rev.)", "mc2_rev"),
        ("Deletion truly removes the content", "mc3_num"),
        ("Control over the post afterwards", "mc4_num"),
        ("Composite withdrawal-control perception", "pdcca_manip"),
    ]
    rows3 = []
    for label, var in manip:
        r = base.welch_t(clean.loc[clean["pdcca"] == "strong", var], clean.loc[clean["pdcca"] == "weak", var])
        rows3.append([label, f"{r['high_m']:.2f} ({r['high_sd']:.2f})", f"{r['low_m']:.2f} ({r['low_sd']:.2f})",
                      f"{r['t']:.2f}", f"{r['df']:.0f}", base.fmt_p(r["p"]), f"{r['d']:.2f}"])
    t3 = ("Table 3. Withdrawal-control (PDCCA) manipulation check",
          ["Item", "Strong M(SD)", "Weak M(SD)", "t", "df", "p", "Cohen's d"], rows3)

    rows4 = [[label, f"{clean[var].mean():.2f}", f"{clean[var].std(ddof=1):.2f}"]
             for label, var in [("Perceived platform record-keeping", "eco1_num"), ("Scenario credibility", "eco2_num")]]
    t4 = ("Table 4. Ecological-validity indicators", ["Indicator", "M", "SD"], rows4)

    involvement = {
        "Affective": "inv_emotion_num",
        "Identity": "inv_identity_num",
        "Location": "inv_location_num",
        "Relational": "inv_relation_num",
    }
    rows4b = []
    for info in base.INFO_ORDER:
        sub = clean[clean["info_type"] == info]
        rows4b.append(
            [base.INFO_LABELS[info], *[f"{sub[var].mean():.2f}" for var in involvement.values()]]
        )
    t4b = (
        "Table 4b. Information-type manipulation check",
        ["Assigned type", *involvement.keys()],
        rows4b,
    )

    out = base.OUT_DIR / "03_manipulation_check.xlsx"
    base.write_tables_xlsx(out, [t3, t4, t4b])
    d = base.welch_t(clean.loc[clean["pdcca"] == "strong", "pdcca_manip"], clean.loc[clean["pdcca"] == "weak", "pdcca_manip"])["d"]
    print(f"[03] manipulation check done, composite Cohen's d = {d:.2f}")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
