"""Stage 04: CFA, reliability, discriminant validity, and common-method checks."""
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
    cfa = base.cfa_and_validity(clean)
    fit = cfa["fit"]
    lab = base.CONSTRUCT_LABELS

    rows5 = [[lab[r["scale"]], r["k"], f"{r['alpha']:.3f}", f"{r['CR']:.3f}", f"{r['AVE']:.3f}"] for r in cfa["rel"]]
    rows5.append([
        "Model fit",
        f"chi2 = {fit['chi2']:.2f}; df = {fit['df']:.0f}; CFI = {fit['CFI']:.3f}; "
        f"TLI = {fit['TLI']:.3f}; RMSEA = {fit['RMSEA']:.3f}; SRMR = {fit['SRMR']:.3f}",
        "", "", "",
    ])
    t5 = ("Table 5. Reliability and convergent validity", ["Scale", "Items", "Cronbach's alpha", "CR", "AVE"], rows5)

    htmt = cfa["htmt"]
    rows6 = [[lab[f], *[f"{htmt.loc[f, g]:.3f}" if f != g else "1.000" for g in htmt.columns]] for f in htmt.index]
    t6 = ("Table 6. HTMT discriminant-validity matrix", ["Scale", *[lab[g] for g in htmt.columns]], rows6)

    one = cfa["one_factor_fit"]
    rows6b = [
        ["Three-factor CFA", f"{fit['chi2']:.2f}", f"{fit['df']:.0f}", f"{fit['CFI']:.3f}", f"{fit['TLI']:.3f}", f"{fit['RMSEA']:.3f}"],
        ["One-factor CFA", f"{one['chi2']:.2f}", f"{one['df']:.0f}", f"{one['CFI']:.3f}", f"{one['TLI']:.3f}", f"{one['RMSEA']:.3f}"],
        ["Harman first factor", f"{cfa['harman_first'] * 100:.1f}% variance", "", "", "", ""],
    ]
    t6b = (
        "Table 6b. Common-method diagnostics",
        ["Model / check", "chi2 / variance", "df", "CFI", "TLI", "RMSEA"],
        rows6b,
    )

    out = base.OUT_DIR / "04_reliability_validity.xlsx"
    base.write_tables_xlsx(out, [t5, t6, t6b])
    print(f"[04] CFA done: CFI = {fit['CFI']:.3f}, TLI = {fit['TLI']:.3f}, RMSEA = {fit['RMSEA']:.3f}, SRMR = {fit['SRMR']:.3f}")
    print(f"     -> {out}")


if __name__ == "__main__":
    main()
