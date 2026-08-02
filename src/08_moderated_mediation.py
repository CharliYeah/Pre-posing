"""Stage 08: withdrawal control moderates the a path (PR -> AR); conditional indirect effects and
the index of moderated mediation (Hayes, 2015; Table 11)."""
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

    h3 = base.h3_ordinal(clean)
    idx_sig = (h3["index"][1] > 0) or (h3["index"][2] < 0)
    rows = [
        ["PR x PDCCA -> AR (a-path interaction)", f"{h3['interaction'][0]:.3f}", base.fmt_p(h3["interaction"][1])],
        ["Conditional indirect, weak control", f"{h3['ind_weak'][0]:.3f}", base.fmt_ci(h3["ind_weak"][1], h3["ind_weak"][2])],
        ["Conditional indirect, strong control", f"{h3['ind_strong'][0]:.3f}", base.fmt_ci(h3["ind_strong"][1], h3["ind_strong"][2])],
        ["Index of moderated mediation (strong-weak)", f"{h3['index'][0]:.3f}", base.fmt_ci(h3["index"][1], h3["index"][2])],
    ]
    verdict = ("Index CI excludes 0: stronger withdrawal control weakens the PR->AR->behavior path (buffering)."
               if idx_sig else "Index CI includes 0: moderation not significant under the ordinal outcome.")
    rows.append(["Note", verdict, ""])
    t11 = ("Table 11. Moderated-mediation test (ordinal outcome)", ["Term", "Estimate", "p / 95% CI"], rows)

    out = base.OUT_DIR / "08_moderated_mediation.xlsx"
    base.write_tables_xlsx(out, [t11])
    print(f"[08] moderated mediation done with {h3['boot_ok']} bootstrap resamples: "
          f"index = {h3['index'][0]:.3f}, {base.fmt_ci(h3['index'][1], h3['index'][2])}")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
