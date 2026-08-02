"""Pre-test (N = 231): manipulation check and scale-validation results.

The anonymized file drops the first 17 identifier columns, so items are addressed by their
positional index in the anonymized layout (below). The first data row is the platform's
sub-header and is skipped. This anonymized file is derived from the 231-person pre-test source
used in the manuscript; direct and quasi-identifiers are not retained.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import semopy
import sklearn.utils.validation as skv

_check_array = skv.check_array


def _compatible_check_array(*args, **kwargs):
    if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _check_array(*args, **kwargs)


skv.check_array = _compatible_check_array
import factor_analyzer.factor_analyzer as factor_module
factor_module.check_array = _compatible_check_array
from factor_analyzer import FactorAnalyzer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "pretest_data_anonymized.xlsx"
OUT = ROOT / "results" / "pretest_scale_validation.xlsx"
OUT.parent.mkdir(parents=True, exist_ok=True)

IDX = dict(time=-1, cond=0, consent=1, read_chk=13, mc1=14, mc2=15, mc3=16,
           pr=list(range(20, 26)), pr_rev=26, ar=list(range(27, 33)),
           bn=list(range(33, 39)), attn=39, strategy=40)


def cronbach_alpha(items: pd.DataFrame) -> float:
    x = items.dropna()
    k = x.shape[1]
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def corrected_item_total(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in items.columns:
        rest = items.drop(columns=[column]).sum(axis=1)
        rows.append([column, items[column].corr(rest)])
    return pd.DataFrame(rows, columns=["Item", "Corrected item-total correlation"])


def main() -> None:
    raw = pd.read_excel(DATA, sheet_name=0)
    df = raw.iloc[1:].reset_index(drop=True)
    cols = list(df.columns)

    item_pos = [IDX["mc1"], IDX["mc2"], IDX["mc3"]] + IDX["pr"] + [IDX["pr_rev"]] + IDX["ar"] + IDX["bn"]
    complete = df[[cols[j] for j in item_pos]].apply(lambda s: pd.to_numeric(s, errors="coerce")).notna().all(axis=1)
    d = df[complete].reset_index(drop=True)
    num = lambda j: pd.to_numeric(d[cols[j]], errors="coerce")
    n = len(d)

    strong = d[cols[IDX["cond"]]].astype(str).str.contains("强撤回控制")

    # composite withdrawal-control perception (MC1, MC2 reversed, MC3)
    comp = pd.concat([num(IDX["mc1"]), 8 - num(IDX["mc2"]), num(IDX["mc3"])], axis=1).mean(axis=1)
    hi, lo = comp[strong].dropna(), comp[~strong].dropna()
    t, p = st.ttest_ind(hi, lo, equal_var=False)
    sp = np.sqrt(((len(hi) - 1) * hi.var(ddof=1) + (len(lo) - 1) * lo.var(ddof=1)) / (len(hi) + len(lo) - 2))
    d_eff = (hi.mean() - lo.mean()) / sp

    PR = pd.concat([num(j) for j in IDX["pr"]] + [8 - num(IDX["pr_rev"])], axis=1)
    AR = pd.concat([num(j) for j in IDX["ar"]], axis=1)
    BN = pd.concat([num(j) for j in IDX["bn"]], axis=1)
    PR.columns = [f"PR{i}" for i in range(1, 8)]
    AR.columns = [f"AR{i}" for i in range(1, 7)]
    BN.columns = [f"BN{i}" for i in range(1, 7)]
    rel = pd.DataFrame({
        "Scale": ["Perceived privacy risk (PR)", "Anticipated regret (AR)", "Perceived benefit (BN)"],
        "Items": [7, 6, 6],
        "Cronbach alpha": [round(cronbach_alpha(PR), 3), round(cronbach_alpha(AR), 3), round(cronbach_alpha(BN), 3)],
    })

    scales = pd.DataFrame({"Withdrawal control": comp, "Perceived privacy risk": PR.mean(axis=1),
                           "Anticipated regret": AR.mean(axis=1), "Perceived benefit": BN.mean(axis=1)})
    corr = scales.corr().round(2)

    item_data = pd.concat([PR, AR, BN], axis=1)
    eigenvalues = np.linalg.eigvalsh(item_data.corr().to_numpy())[::-1]
    efa = pd.DataFrame({
        "Factor": np.arange(1, len(eigenvalues) + 1),
        "Eigenvalue": eigenvalues,
        "Variance percent": eigenvalues / len(eigenvalues) * 100,
        "Cumulative percent": np.cumsum(eigenvalues) / len(eigenvalues) * 100,
    })
    factor_model = FactorAnalyzer(n_factors=3, rotation="varimax", method="minres")
    factor_model.fit(item_data)
    factor_variance = factor_model.get_factor_variance()
    efa_variance = pd.DataFrame({
        "Factor": [1, 2, 3],
        "SS loading": factor_variance[0],
        "Variance percent": factor_variance[1] * 100,
        "Cumulative percent": factor_variance[2] * 100,
    })
    efa_loadings = pd.DataFrame(
        factor_model.loadings_, index=item_data.columns, columns=["Factor 1", "Factor 2", "Factor 3"]
    )
    item_checks = pd.concat([
        corrected_item_total(PR).assign(Scale="PR"),
        corrected_item_total(AR).assign(Scale="AR"),
        corrected_item_total(BN).assign(Scale="BN"),
    ], ignore_index=True)

    model_desc = """
    PR =~ PR1 + PR2 + PR3 + PR4 + PR5 + PR6 + PR7
    AR =~ AR1 + AR2 + AR3 + AR4 + AR5 + AR6
    BN =~ BN1 + BN2 + BN3 + BN4 + BN5 + BN6
    """
    model = semopy.Model(model_desc)
    model.fit(item_data, obj="MLW")
    loadings = model.inspect(std_est=True)
    ave = {}
    for factor in ["PR", "AR", "BN"]:
        lam = loadings[(loadings["op"] == "~") & (loadings["rval"] == factor)]["Est. Std"].astype(float)
        ave[factor] = float(np.mean(np.square(lam)))
    construct_corr = pd.DataFrame({"PR": PR.mean(axis=1), "AR": AR.mean(axis=1), "BN": BN.mean(axis=1)}).corr()
    fl = construct_corr.copy()
    for factor in fl.columns:
        fl.loc[factor, factor] = np.sqrt(ave[factor])

    manip = pd.DataFrame({
        "Indicator": ["Composite withdrawal-control perception"],
        "Strong M": [round(hi.mean(), 2)], "Strong SD": [round(hi.std(ddof=1), 2)],
        "Weak M": [round(lo.mean(), 2)], "Weak SD": [round(lo.std(ddof=1), 2)],
        "t": [round(float(t), 2)], "Cohen d": [round(float(d_eff), 2)],
    })
    strat = d[cols[IDX["strategy"]]].value_counts().rename_axis("Strategy").reset_index(name="Count")

    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.DataFrame({"Item": ["Analysis N", "Strong condition", "Weak condition"],
                      "Value": [n, int(strong.sum()), int((~strong).sum())]}).to_excel(w, sheet_name="Sample", index=False)
        manip.to_excel(w, sheet_name="Manipulation", index=False)
        rel.to_excel(w, sheet_name="Reliability", index=False)
        corr.to_excel(w, sheet_name="Correlations")
        efa.to_excel(w, sheet_name="EFA_Eigenvalues", index=False)
        efa_variance.to_excel(w, sheet_name="EFA_Variance", index=False)
        efa_loadings.to_excel(w, sheet_name="EFA_Loadings")
        item_checks.to_excel(w, sheet_name="Item_Diagnostics", index=False)
        fl.to_excel(w, sheet_name="Fornell_Larcker")
        strat.to_excel(w, sheet_name="Strategy", index=False)

    print(f"[pretest] N={n} (strong {int(strong.sum())} / weak {int((~strong).sum())})")
    print(f"          manipulation d={d_eff:.2f} (t={t:.2f}); alpha PR={cronbach_alpha(PR):.3f} "
          f"AR={cronbach_alpha(AR):.3f} BN={cronbach_alpha(BN):.3f}")
    print(f"          eigenvalues > 1: {int((eigenvalues > 1).sum())}; "
          f"three-factor EFA explains {efa_variance.loc[2, 'Cumulative percent']:.1f}%")
    print(f"          -> {OUT}")


if __name__ == "__main__":
    main()
