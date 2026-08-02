"""Shared functions and constants for all analysis stages: cleaning, reliability,
CFA, ordinal mediation, and writing result tables to Excel.

Column keys and category values are the original (Chinese) survey wordings, so they
match the data file; docstrings and comments are in English.
"""
from __future__ import annotations

import itertools
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.stats as st
import semopy
import statsmodels.api as sm
import statsmodels.formula.api as smf
import sklearn.utils.validation as skv
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import minimize
from scipy.special import expit
from statsmodels.stats.anova import anova_lm
from statsmodels.miscmodels.ordinal_model import OrderedModel

_check_array = skv.check_array


def _compatible_check_array(*args, **kwargs):
    if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _check_array(*args, **kwargs)


skv.check_array = _compatible_check_array
import factor_analyzer.factor_analyzer as factor_module
factor_module.check_array = _compatible_check_array
from factor_analyzer import FactorAnalyzer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "survey_data_anonymized.xlsx"
OUT_DIR = PROJECT_ROOT / "results"

BOOT_MAIN = int(os.getenv("BOOT_MAIN", "5000"))
BOOT_SUB = int(os.getenv("BOOT_SUB", "5000"))
SEED = 42
BOOT_JOBS = max(1, min(int(os.getenv("ANALYSIS_JOBS", "8")), os.cpu_count() or 1))

BLUE_RANGE_CUT = 3  # within-person range on the three synonymous filler items flagged as careless


# ---- Column keys (original survey wordings) ----
COL = {
    "random": "随机元素",
    "gender": "请选择你的性别",
    "age": "请选择你的年龄段",
    "edu": "请选择您的最高学历",
    "use": "您平均每天使用社交媒体的时长",
    "prior": "过去，您曾删除、隐藏或调整自己已发布内容的可见范围",
    "mc1": "在这个平台上，删除后我还能有效阻止这条内容继续被他人访问。",
    "mc2": "即使我删除，这条内容仍会继续被他人看到或传播。",
    "mc3": "在这个平台上，删除能让这条内容真正不再留存和传播。",
    "mc4": "对于这条内容发布之后的去向，我是有掌控力的。",
    "eco1": "这个平台对平台上的内容有很强的记录与管理能力。",
    "eco2": "刚才的平台说明与发布情境，对我来说是可信、可代入的。",
    "inv_emotion": "你设想要发布的这条内容，在多大程度上涉及或体现了以下方面？-您的情绪状态或心情。",
    "inv_identity": "你设想要发布的这条内容，在多大程度上涉及或体现了以下方面？-我的身份特征（外貌、职业、生活方式等）",
    "inv_location": "你设想要发布的这条内容，在多大程度上涉及或体现了以下方面？-我的位置或行踪。",
    "inv_relation": "你设想要发布的这条内容，在多大程度上涉及或体现了以下方面？-我与他人的关系（涉及他人）",
    "q61": "请根据你的一般情况作答",
    "blue1": "您个人比较偏好蓝色。",
    "blue2": "相比其他颜色，我更常选择蓝色的物品。",
    "blue3": "蓝色让我感到舒适。",
    "attention": "本题检测是否认真作答",
    "strategy": "如果是你，你最可能怎么处理这条动态？",
}

PR_COLS = [
    "发布这类内容，可能给我带来隐私上的损失。",
    "发布后，我的个人信息可能被他人不当获取或使用。",
    "发布这类内容，我的隐私被侵犯的可能性较高。",
    "发布这类内容，可能对我的个人形象或声誉造成不利影响。",
    "发布这条内容，可能引发我难以预料的后果。",
    "发布这条内容，可能使我的个人信息被更多无关的人看到。",
    "总体而言，在社交平台上发布这类内容是有风险的。",
]
BN_COLS = [
    "发布这类内容能带给我有价值的回应（如关注、支持、反馈）。",
    "发布这类内容有助于我与他人保持联系与互动。",
    "发布这类内容能让我按自己希望的方式表达或呈现自己。",
    "发布这类内容会让我感到愉快或满足。",
    "发布这类内容对我利大于弊。",
    "总体而言，发布这类内容对我是有好处的。",
]
AR_COLS = [
    "如果我发布了这条内容，事后我会感到后悔。",
    "如果我发布了这条内容，之后我会希望自己当初没有发。",
    "如果我发布了这条内容，我会为发了它而感到懊恼。",
    "一想到发布之后可能发生的情况，我就觉得发布会让我后悔。",
    "如果我发布了这条内容，事后我会责怪自己。",
    "如果我发布了这条内容，我会觉得这是个错误的决定。",
]

# Ordered category values as they appear in the data
INFO_ORDER = ["情感", "身份", "位置", "关系"]
STRATEGY_REF = "立即原样发布（不做任何限制）"
STRATEGY_ORDER = [
    STRATEGY_REF,
    "限制可见范围后发布（如仅好友可见）",
    "修改内容后再发布",
    "设为限时可见（如 24 小时后自动消失）",
    "放弃发布",
]

# English display labels for result tables
CONSTRUCT_LABELS = {
    "PR": "Perceived privacy risk",
    "BN": "Perceived benefit",
    "AR": "Anticipated regret",
}
INFO_LABELS = {"情感": "Affective", "身份": "Identity", "位置": "Location", "关系": "Relational"}
STRATEGY_LABELS = {
    STRATEGY_ORDER[0]: "Post as-is",
    STRATEGY_ORDER[1]: "Restrict audience",
    STRATEGY_ORDER[2]: "Edit before posting",
    STRATEGY_ORDER[3]: "Ephemeral (time-limited)",
    STRATEGY_ORDER[4]: "Abstain",
}

# The five strategies collapse to three ordered levels for the models:
#   post as-is (0) < adjusted [restrict / edit / ephemeral] (1) < abstain (2).
# The merge is an a priori construct decision (the three middle options act on
# different dimensions and cannot be strength-ordered); descriptive distributions
# keep the original five categories.
def to_ordinal3(codes):
    codes = np.asarray(codes)
    return np.where(codes == 0, 0, np.where(codes == 4, 2, 1)).astype(int)

STRATEGY3_LABELS = {0: "Post as-is", 1: "Adjusted (restrict/edit/ephemeral)", 2: "Abstain"}


# ---- Formatting helpers ----
def to_num(s: pd.Series) -> pd.Series:
    mapping = {"选完全不涉及": 1, "高度涉及": 7}
    return pd.to_numeric(s.replace(mapping), errors="coerce")


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


def fmt_ci(lo: float, hi: float, digits: int = 3) -> str:
    return f"95% CI [{lo:.{digits}f}, {hi:.{digits}f}]"


# ---- Reading and cleaning ----
def add_analysis_variables(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["pdcca"] = np.where(d[COL["random"]].astype(str).str.contains("高撤回控制"), "strong", "weak")
    d["pdcca_code"] = (d["pdcca"] == "strong").astype(int)
    d["info_type"] = pd.Categorical(
        d[COL["random"]].astype(str).str.extract("(情感|身份|位置|关系)", expand=False),
        categories=INFO_ORDER,
        ordered=True,
    )
    d["attention_num"] = to_num(d[COL["attention"]])
    d["q61_num"] = to_num(d[COL["q61"]])
    for key in ["blue1", "blue2", "blue3", "prior", "mc1", "mc2", "mc3", "mc4", "eco1", "eco2"]:
        d[f"{key}_num"] = to_num(d[COL[key]])
    for key in ["inv_emotion", "inv_identity", "inv_location", "inv_relation"]:
        d[f"{key}_num"] = to_num(d[COL[key]])

    for i, col in enumerate(PR_COLS, 1):
        d[f"pr{i}"] = to_num(d[col])
    for i, col in enumerate(BN_COLS, 1):
        d[f"bn{i}"] = to_num(d[col])
    for i, col in enumerate(AR_COLS, 1):
        d[f"ar{i}"] = to_num(d[col])
    d["mc2_rev"] = 8 - d["mc2_num"]
    d["pdcca_manip"] = d[["mc1_num", "mc2_rev", "mc3_num", "mc4_num"]].mean(axis=1)
    d["PR"] = d[[f"pr{i}" for i in range(1, 8)]].mean(axis=1)
    d["BN"] = d[[f"bn{i}" for i in range(1, 7)]].mean(axis=1)
    d["AR"] = d[[f"ar{i}" for i in range(1, 7)]].mean(axis=1)
    d["prior_exp"] = d["prior_num"]
    return d


def load_clean(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the survey file, build analysis variables, and flag response quality.

    Rows with consistency_pass == True enter the analysis. The first data row is the
    platform's sub-header and is dropped via iloc[1:].
    """
    raw = pd.read_excel(data_path, sheet_name=0)
    df0 = raw.iloc[1:].reset_index(drop=True).copy()
    df = add_analysis_variables(df0)
    b = df[["blue1_num", "blue2_num", "blue3_num"]]
    df["blue_range"] = b.max(axis=1) - b.min(axis=1)
    df["consistency_pass"] = (
        (df["attention_num"] == 1)
        & (df["q61_num"] == 1)
        & (df["blue_range"] < BLUE_RANGE_CUT)
    )
    return df


def make_covariates(
    data: pd.DataFrame,
    include_info: bool = True,
    include_prior: bool = True,
    include_involvement: bool = True,
    include_pdcca: bool = True,
) -> pd.DataFrame:
    columns = {}
    if include_prior:
        columns["prior_exp"] = data["prior_exp"]
    if include_involvement:
        columns.update(
            {
                "inv_emotion": data["inv_emotion_num"],
                "inv_identity": data["inv_identity_num"],
                "inv_location": data["inv_location_num"],
                "inv_relation": data["inv_relation_num"],
            }
        )
    if include_pdcca:
        columns["pdcca_code"] = data["pdcca_code"]
    x = pd.DataFrame(columns, index=data.index)
    if include_info:
        info = pd.get_dummies(data["info_type"].astype(str), prefix="info", drop_first=True, dtype=float)
        x = pd.concat([x, info], axis=1)
    return x.astype(float)


# ---- Reliability, validity, descriptives ----
def alpha(items: pd.DataFrame) -> float:
    x = items.dropna()
    k = x.shape[1]
    if k < 2:
        return np.nan
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def cohen_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()
    n1, n2 = len(x), len(y)
    pooled = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    return float((x.mean() - y.mean()) / pooled)


def welch_t(high: pd.Series, low: pd.Series) -> dict:
    high = pd.to_numeric(high, errors="coerce").dropna()
    low = pd.to_numeric(low, errors="coerce").dropna()
    t, p = st.ttest_ind(high, low, equal_var=False)
    v1, v2 = high.var(ddof=1), low.var(ddof=1)
    n1, n2 = len(high), len(low)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    return {
        "high_m": float(high.mean()), "high_sd": float(high.std(ddof=1)),
        "low_m": float(low.mean()), "low_sd": float(low.std(ddof=1)),
        "t": float(t), "df": float(df), "p": float(p), "d": cohen_d(high, low),
    }


def cramers_v(tab: pd.DataFrame) -> tuple[float, float, int, float]:
    chi2, p, df, _ = st.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    k = min(tab.shape[0] - 1, tab.shape[1] - 1)
    v = math.sqrt(chi2 / (n * k)) if k > 0 else np.nan
    return float(chi2), float(p), int(df), float(v)


def one_way_anova(df: pd.DataFrame, dv: str, group: str = "info_type") -> dict:
    m = smf.ols(f"{dv} ~ C({group})", data=df).fit()
    aov = anova_lm(m, typ=2)
    ss_between = float(aov.loc[f"C({group})", "sum_sq"])
    ss_res = float(aov.loc["Residual", "sum_sq"])
    return {
        "F": float(aov.loc[f"C({group})", "F"]),
        "df1": int(aov.loc[f"C({group})", "df"]),
        "df2": int(aov.loc["Residual", "df"]),
        "p": float(aov.loc[f"C({group})", "PR(>F)"]),
        "eta2": ss_between / (ss_between + ss_res),
    }


def factorial_anova(df: pd.DataFrame, dv: str) -> list[dict]:
    """Type-II 2 x 4 ANOVA with partial eta squared for each experimental term."""
    model = smf.ols(f"{dv} ~ C(pdcca) * C(info_type)", data=df).fit()
    table = anova_lm(model, typ=2)
    residual_ss = float(table.loc["Residual", "sum_sq"])
    rows = []
    labels = {
        "C(pdcca)": "Withdrawal control",
        "C(info_type)": "Information type",
        "C(pdcca):C(info_type)": "Interaction",
    }
    for term, label in labels.items():
        ss = float(table.loc[term, "sum_sq"])
        rows.append(
            {
                "term": label,
                "F": float(table.loc[term, "F"]),
                "df1": int(table.loc[term, "df"]),
                "df2": int(table.loc["Residual", "df"]),
                "p": float(table.loc[term, "PR(>F)"]),
                "partial_eta2": ss / (ss + residual_ss),
            }
        )
    return rows


def posthoc_bonferroni(df: pd.DataFrame, dv: str) -> list[dict]:
    pairs = []
    n_tests = math.comb(len(INFO_ORDER), 2)
    for a, b in itertools.combinations(INFO_ORDER, 2):
        xa = df.loc[df["info_type"] == a, dv].dropna()
        xb = df.loc[df["info_type"] == b, dv].dropna()
        _t, p = st.ttest_ind(xa, xb, equal_var=False)
        pairs.append(
            {"pair": f"{INFO_LABELS[a]}-{INFO_LABELS[b]}",
             "diff": float(xa.mean() - xb.mean()),
             "p_adj": float(min(p * n_tests, 1.0))}
        )
    return pairs


def cfa_and_validity(data: pd.DataFrame) -> dict:
    """Three-factor CFA (PR/BN/AR): fit indices, reliability/AVE, and the HTMT matrix."""
    item_map = {
        "PR": [f"pr{i}" for i in range(1, 8)],
        "BN": [f"bn{i}" for i in range(1, 7)],
        "AR": [f"ar{i}" for i in range(1, 7)],
    }
    items = [item for xs in item_map.values() for item in xs]
    x = data[items].dropna().copy()
    desc = """
    PR =~ pr1 + pr2 + pr3 + pr4 + pr5 + pr6 + pr7
    BN =~ bn1 + bn2 + bn3 + bn4 + bn5 + bn6
    AR =~ ar1 + ar2 + ar3 + ar4 + ar5 + ar6
    PR ~~ BN
    PR ~~ AR
    BN ~~ AR
    """
    model = semopy.Model(desc)
    model.fit(x, obj="MLW")
    stats = semopy.calc_stats(model).iloc[0]
    sigma = model.calc_sigma()[0]
    observed_order = model.vars["observed"]
    s_corr = x[observed_order].corr().to_numpy()
    sd = np.sqrt(np.diag(sigma))
    implied_corr = sigma / np.outer(sd, sd)
    lower = np.tril_indices_from(s_corr, k=-1)
    srmr = float(np.sqrt(np.mean((s_corr[lower] - implied_corr[lower]) ** 2)))
    fit = {
        "chi2": float(stats.get("chi2", np.nan)),
        "df": float(stats.get("DoF", np.nan)),
        "p": float(stats.get("chi2 p-value", np.nan)),
        "CFI": float(stats.get("CFI", np.nan)),
        "TLI": float(stats.get("TLI", np.nan)),
        "RMSEA": float(stats.get("RMSEA", np.nan)),
        "SRMR": srmr,
    }
    one_desc = "CMV =~ " + " + ".join(items)
    one_model = semopy.Model(one_desc)
    one_model.fit(x, obj="MLW")
    one_stats = semopy.calc_stats(one_model).iloc[0]
    one_fit = {
        "chi2": float(one_stats.get("chi2", np.nan)),
        "df": float(one_stats.get("DoF", np.nan)),
        "CFI": float(one_stats.get("CFI", np.nan)),
        "TLI": float(one_stats.get("TLI", np.nan)),
        "RMSEA": float(one_stats.get("RMSEA", np.nan)),
    }
    eigenvalues = np.linalg.eigvalsh(x.corr().to_numpy())[::-1]
    harman_first = float(eigenvalues[0] / eigenvalues.sum())
    insp = model.inspect(std_est=True)
    load = insp[insp["op"] == "~"].copy()
    rel_rows = []
    for factor, its in item_map.items():
        lambdas = np.abs(load[load["rval"] == factor]["Est. Std"].astype(float).to_numpy())
        cr = (lambdas.sum() ** 2) / ((lambdas.sum() ** 2) + np.sum(1 - lambdas**2))
        rel_rows.append(
            {"scale": factor, "k": len(its), "alpha": alpha(x[its]),
             "CR": float(cr), "AVE": float(np.mean(lambdas**2))}
        )
    corr = x.corr()
    htmt = pd.DataFrame(index=item_map.keys(), columns=item_map.keys(), dtype=float)
    for f1, f2 in itertools.product(item_map.keys(), item_map.keys()):
        if f1 == f2:
            htmt.loc[f1, f2] = 1.0
            continue
        hetero = [abs(corr.loc[a, b]) for a in item_map[f1] for b in item_map[f2]]
        mono1 = [abs(corr.loc[a, b]) for a, b in itertools.combinations(item_map[f1], 2)]
        mono2 = [abs(corr.loc[a, b]) for a, b in itertools.combinations(item_map[f2], 2)]
        htmt.loc[f1, f2] = float(np.mean(hetero) / math.sqrt(np.mean(mono1) * np.mean(mono2)))
    return {
        "n": len(x),
        "fit": fit,
        "one_factor_fit": one_fit,
        "harman_first": harman_first,
        "rel": rel_rows,
        "htmt": htmt,
    }


# ---- Ordinal-logistic mediation and moderated mediation ----
def strategy_frame(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (aligned d, covariates cov, ordinal outcome Yc); PR/AR standardized as PRz/ARz."""
    d = clean[clean[COL["strategy"]].isin(STRATEGY_ORDER)].copy()
    d["Y"] = to_ordinal3(pd.Categorical(d[COL["strategy"]], categories=STRATEGY_ORDER, ordered=True).codes)
    d["PRz"] = (d["PR"] - d["PR"].mean()) / d["PR"].std(ddof=0)
    d["ARz"] = (d["AR"] - d["AR"].mean()) / d["AR"].std(ddof=0)
    need = ["PRz", "ARz", "Y", "prior_exp", "inv_emotion_num", "inv_identity_num",
            "inv_location_num", "inv_relation_num"]
    d = d.dropna(subset=need).copy()
    cov = make_covariates(d, include_info=True).loc[d.index]
    return d, cov, d["Y"].astype(int).to_numpy()


def _ord_fit(X: np.ndarray, y: np.ndarray, start_params=None):
    return OrderedModel(y, X, distr="logit").fit(
        method="bfgs", maxiter=300, disp=False, start_params=start_params
    )


def _fast_ordinal_start(result, n_predictors: int) -> np.ndarray:
    thresholds = result.model.transform_threshold_params(result.params)[1:-1]
    return np.concatenate(
        [
            np.asarray(result.params[:n_predictors], dtype=float),
            [float(thresholds[0]), float(np.log(thresholds[1] - thresholds[0]))],
        ]
    )


def _fast_ordinal_beta(X: np.ndarray, y: np.ndarray, start: np.ndarray):
    """Fit the same three-level cumulative logit with an analytic gradient."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    p = X.shape[1]

    def objective(params):
        beta = params[:p]
        cut1 = params[p]
        delta = np.exp(np.clip(params[p + 1], -12, 12))
        cut2 = cut1 + delta
        eta = X @ beta
        cdf1 = expit(cut1 - eta)
        cdf2 = expit(cut2 - eta)
        pdf1 = cdf1 * (1 - cdf1)
        pdf2 = cdf2 * (1 - cdf2)
        probability = np.where(y == 0, cdf1, np.where(y == 1, cdf2 - cdf1, 1 - cdf2))
        probability = np.clip(probability, 1e-12, 1)

        d_eta = np.where(y == 0, -pdf1, np.where(y == 1, pdf1 - pdf2, pdf2)) / probability
        d_cut1 = np.where(y == 0, pdf1, np.where(y == 1, -pdf1, 0.0)) / probability
        d_cut2 = np.where(y == 0, 0.0, np.where(y == 1, pdf2, -pdf2)) / probability
        gradient = np.empty_like(params)
        gradient[:p] = X.T @ d_eta
        gradient[p] = np.sum(d_cut1 + d_cut2)
        gradient[p + 1] = np.sum(d_cut2) * delta
        return -float(np.log(probability).sum()), -gradient

    fit = minimize(
        objective,
        np.asarray(start, dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not fit.success or not np.all(np.isfinite(fit.x)):
        return None
    return fit.x[:p]


def _run_bootstrap(worker, n_boot: int, seed: int) -> np.ndarray:
    """Run deterministic bootstrap replicates in parallel and keep successful fits."""
    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.int64).max, size=n_boot)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        values = Parallel(n_jobs=BOOT_JOBS, batch_size=8)(
            delayed(worker)(int(s)) for s in seeds
        )
    out = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    required = min(n_boot, max(100, int(0.95 * n_boot)))
    if len(out) < required:
        raise RuntimeError(f"Only {len(out)} of {n_boot} bootstrap models converged")
    return out


def h2_ordinal(clean: pd.DataFrame, n_boot: int = BOOT_MAIN, seed: int = SEED) -> dict:
    """PR -> AR -> strategy via ordinal logit with a KHB decomposition; bootstrap CI."""
    d, cov, Yc = strategy_frame(clean)
    covM = cov.to_numpy(float)
    PRz, ARz = d["PRz"].to_numpy(float), d["ARz"].to_numpy(float)

    # a path ARz ~ PRz + cov (OLS); residual ar_res feeds the KHB reduced model
    Xa = np.column_stack([np.ones(len(d)), PRz, covM])
    a_hat = np.linalg.lstsq(Xa, ARz, rcond=None)[0]
    a_PR = a_hat[1]
    ar_res = ARz - Xa @ a_hat

    # full ordinal model -> b(AR), c'(PR); KHB reduced model -> total(PR)
    rf = _ord_fit(np.column_stack([PRz, ARz, covM]), Yc)
    b_AR, cprime = rf.params[1], rf.params[0]
    b_p, cprime_p = rf.pvalues[1], rf.pvalues[0]
    rr = _ord_fit(np.column_stack([PRz, ar_res, covM]), Yc)
    total = rr.params[0]
    indirect_khb = total - cprime

    rt = _ord_fit(np.column_stack([PRz, covM]), Yc)
    total_only_p = rt.pvalues[0]

    n = len(d)
    full_start = _fast_ordinal_start(rf, 2 + covM.shape[1])
    def one_boot(rep_seed: int):
        idx = np.random.default_rng(rep_seed).integers(0, n, n)
        try:
            ah = np.linalg.lstsq(Xa[idx], ARz[idx], rcond=None)[0]
            beta = _fast_ordinal_beta(
                np.column_stack([PRz[idx], ARz[idx], covM[idx]]), Yc[idx], full_start
            )
            if beta is None:
                return None
            return float(ah[1] * beta[1])
        except Exception:
            return None
    boot = _run_bootstrap(one_boot, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n, "a": a_PR,
        "b": (b_AR, np.exp(b_AR), b_p),
        "cprime": (cprime, np.exp(cprime), cprime_p),
        "total": (total, np.exp(total), total_only_p),
        "indirect": (indirect_khb, lo, hi),
        "indirect_khb": indirect_khb,
        "boot_ok": len(boot),
    }


def h3_ordinal(clean: pd.DataFrame, n_boot: int = BOOT_MAIN, seed: int = SEED + 7) -> dict:
    """PDCCA moderates the a path (PR -> AR); conditional indirect effects + index."""
    d, cov, Yc = strategy_frame(clean)
    cov_np = cov.drop(columns=["pdcca_code"]).to_numpy(float)
    pdcca = d["pdcca_code"].to_numpy(float)
    PRc = (d["PRz"] - d["PRz"].mean()).to_numpy(float)
    ARz = d["ARz"].to_numpy(float)
    PRxW = PRc * pdcca
    n = len(d)

    def fit_once(PRc, ARz, pdcca, PRxW, covM, Yc, start_params=None):
        ah = np.linalg.lstsq(np.column_stack([np.ones(len(PRc)), PRc, pdcca, PRxW, covM]), ARz, rcond=None)[0]
        a_w, a_int = ah[1], ah[3]  # a path in the weak condition; strong-weak difference
        yy = _ord_fit(
            np.column_stack([PRc, ARz, pdcca, covM]),
            Yc,
            start_params=start_params,
        )
        return a_w, a_int, yy.params[1], yy

    a_w, a_int, b, yy = fit_once(PRc, ARz, pdcca, PRxW, cov_np, Yc)
    int_p = sm.OLS(ARz, np.column_stack([np.ones(n), PRc, pdcca, PRxW, cov_np])).fit().pvalues[3]
    outcome_start = _fast_ordinal_start(yy, 3 + cov_np.shape[1])

    def one_boot(rep_seed: int):
        idx = np.random.default_rng(rep_seed).integers(0, n, n)
        try:
            design_a = np.column_stack(
                [np.ones(len(idx)), PRc[idx], pdcca[idx], PRxW[idx], cov_np[idx]]
            )
            ah = np.linalg.lstsq(design_a, ARz[idx], rcond=None)[0]
            beta = _fast_ordinal_beta(
                np.column_stack([PRc[idx], ARz[idx], pdcca[idx], cov_np[idx]]),
                Yc[idx],
                outcome_start,
            )
            if beta is None:
                return None
            aw, ai, bb = ah[1], ah[3], beta[1]
            return float(aw * bb), float((aw + ai) * bb), float(ai * bb)
        except Exception:
            return None
    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.int64).max, size=n_boot)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        values = Parallel(n_jobs=BOOT_JOBS, batch_size=8)(
            delayed(one_boot)(int(s)) for s in seeds
        )
    values = [v for v in values if v is not None and np.all(np.isfinite(v))]
    required = min(n_boot, max(100, int(0.95 * n_boot)))
    if len(values) < required:
        raise RuntimeError(f"Only {len(values)} of {n_boot} bootstrap models converged")
    bw, bs, bi = np.asarray(values, dtype=float).T
    return {
        "n": n,
        "interaction": (a_int, int_p),
        "b": (b, np.exp(b), yy.pvalues[1]),
        "ind_weak": (a_w * b, *np.percentile(bw, [2.5, 97.5])),
        "ind_strong": ((a_w + a_int) * b, *np.percentile(bs, [2.5, 97.5])),
        "index": (a_int * b, *np.percentile(bi, [2.5, 97.5])),
        "boot_ok": len(values),
    }


def h2_indirect_only(clean: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Re-estimate the ordinal indirect effect on a subsample (no info-type dummies)."""
    d = clean[clean[COL["strategy"]].isin(STRATEGY_ORDER)].copy()
    d["Y"] = to_ordinal3(pd.Categorical(d[COL["strategy"]], categories=STRATEGY_ORDER, ordered=True).codes)
    d["PRz"] = (d["PR"] - d["PR"].mean()) / d["PR"].std(ddof=0)
    d["ARz"] = (d["AR"] - d["AR"].mean()) / d["AR"].std(ddof=0)
    need = ["PRz", "ARz", "Y", "prior_exp", "inv_emotion_num", "inv_identity_num",
            "inv_location_num", "inv_relation_num"]
    d = d.dropna(subset=need).copy()
    covM = make_covariates(d, include_info=False).loc[d.index].to_numpy(float)
    PRz, ARz = d["PRz"].to_numpy(float), d["ARz"].to_numpy(float)
    Yc = d["Y"].astype(int).to_numpy()
    n = len(d)
    Xa = np.column_stack([np.ones(n), PRz, covM])
    a_hat = np.linalg.lstsq(Xa, ARz, rcond=None)[0]
    ar_res = ARz - Xa @ a_hat
    rf = _ord_fit(np.column_stack([PRz, ARz, covM]), Yc)
    rr = _ord_fit(np.column_stack([PRz, ar_res, covM]), Yc)
    ind0 = rr.params[0] - rf.params[0]
    full_start = _fast_ordinal_start(rf, 2 + covM.shape[1])
    def one_boot(rep_seed: int):
        idx = np.random.default_rng(rep_seed).integers(0, n, n)
        try:
            ah = np.linalg.lstsq(Xa[idx], ARz[idx], rcond=None)[0]
            beta = _fast_ordinal_beta(
                np.column_stack([PRz[idx], ARz[idx], covM[idx]]), Yc[idx], full_start
            )
            if beta is None:
                return None
            return float(ah[1] * beta[1])
        except Exception:
            return None
    boot = _run_bootstrap(one_boot, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": n, "ind": ind0, "lo": lo, "hi": hi, "boot_ok": len(boot)}


def multinomial_logit(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Multinomial logit for strategy choice (reference: post as-is); no ordering assumption."""
    d = data.dropna(
        subset=["PR", "AR", "prior_exp", "inv_emotion_num", "inv_identity_num",
                "inv_location_num", "inv_relation_num", COL["strategy"]]
    ).copy()
    d = d[d[COL["strategy"]].isin(STRATEGY_ORDER)].copy()
    d["strategy_code"] = to_ordinal3(pd.Categorical(d[COL["strategy"]], categories=STRATEGY_ORDER, ordered=True).codes)
    cov = make_covariates(d, include_info=True)
    x = sm.add_constant(pd.concat([d[["PR", "AR"]], cov], axis=1), has_constant="add").astype(float)
    res = sm.MNLogit(d["strategy_code"].astype(int), x).fit(method="newton", maxiter=200, disp=False)
    rows = []
    for col in res.params.columns:
        label = STRATEGY3_LABELS[int(col) + 1]
        for term in ["PR", "AR"]:
            coef, se = float(res.params.loc[term, col]), float(res.bse.loc[term, col])
            rows.append(
                {"strategy": label, "predictor": term, "OR": math.exp(coef),
                 "CI_low": math.exp(coef - 1.96 * se), "CI_high": math.exp(coef + 1.96 * se),
                 "p": float(res.pvalues.loc[term, col])}
            )
    return pd.DataFrame(rows), len(d)


def extended_behavioral_model(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Ordinal model with risk, regret, and perceived benefit entered together."""
    d, cov, y = strategy_frame(data)
    d = d.dropna(subset=["BN"]).copy()
    cov = cov.loc[d.index]
    y = d["Y"].astype(int).to_numpy()
    x = np.column_stack(
        [d["PRz"].to_numpy(float), d["ARz"].to_numpy(float), d["BN"].to_numpy(float), cov.to_numpy(float)]
    )
    result = _ord_fit(x, y)
    terms = ["Perceived privacy risk (standardized)", "Anticipated regret (standardized)", "Perceived benefit"]
    rows = []
    for i, term in enumerate(terms):
        coef = float(result.params[i])
        se = float(result.bse[i])
        rows.append(
            {
                "term": term,
                "coef": coef,
                "OR": math.exp(coef),
                "CI_low": math.exp(coef - 1.96 * se),
                "CI_high": math.exp(coef + 1.96 * se),
                "p": float(result.pvalues[i]),
            }
        )
    return pd.DataFrame(rows), len(d)


def proportional_odds_diagnostic(data: pd.DataFrame) -> pd.DataFrame:
    """Compare predictor coefficients across the two cumulative logit cut points."""
    d, cov, y = strategy_frame(data)
    d = d.dropna(subset=["BN"]).copy()
    cov = cov.loc[d.index]
    y = d["Y"].astype(int).to_numpy()
    predictors = pd.DataFrame(
        {
            "PR": d["PRz"],
            "AR": d["ARz"],
            "BN": d["BN"],
        },
        index=d.index,
    )
    predictors = pd.concat([predictors, cov], axis=1).astype(float)
    x = sm.add_constant(predictors, has_constant="add")
    rows = []
    for label, binary_y in (("Adjusted-or-abstain vs post-as-is", y >= 1), ("Abstain vs lower levels", y >= 2)):
        fit = sm.Logit(binary_y.astype(int), x).fit(method="newton", maxiter=200, disp=False)
        for term in ["PR", "AR", "BN"]:
            rows.append(
                {
                    "cutpoint": label,
                    "predictor": term,
                    "coef": float(fit.params[term]),
                    "SE": float(fit.bse[term]),
                    "p": float(fit.pvalues[term]),
                }
            )
    return pd.DataFrame(rows)


def mediation_point_variant(
    data: pd.DataFrame,
    *,
    include_prior: bool,
    include_involvement: bool,
    include_info: bool,
) -> dict:
    """KHB point estimate under a named covariate specification."""
    d = data[data[COL["strategy"]].isin(STRATEGY_ORDER)].copy()
    raw_codes = pd.Categorical(d[COL["strategy"]], categories=STRATEGY_ORDER, ordered=True).codes
    d["Y"] = to_ordinal3(raw_codes)
    d["PRz"] = (d["PR"] - d["PR"].mean()) / d["PR"].std(ddof=0)
    d["ARz"] = (d["AR"] - d["AR"].mean()) / d["AR"].std(ddof=0)
    cov = make_covariates(
        d,
        include_info=include_info,
        include_prior=include_prior,
        include_involvement=include_involvement,
        include_pdcca=True,
    )
    complete = d[["PRz", "ARz", "Y"]].notna().all(axis=1) & cov.notna().all(axis=1)
    d = d.loc[complete].copy()
    cov = cov.loc[complete]
    pr = d["PRz"].to_numpy(float)
    ar = d["ARz"].to_numpy(float)
    y = d["Y"].astype(int).to_numpy()
    cov_m = cov.to_numpy(float)
    xa = np.column_stack([np.ones(len(d)), pr, cov_m])
    a_hat = np.linalg.lstsq(xa, ar, rcond=None)[0]
    residual = ar - xa @ a_hat
    full = _ord_fit(np.column_stack([pr, ar, cov_m]), y)
    reduced = _ord_fit(np.column_stack([pr, residual, cov_m]), y)
    indirect = float(reduced.params[0] - full.params[0])
    return {
        "n": len(d),
        "indirect": indirect,
        "direct": float(full.params[0]),
        "total": float(reduced.params[0]),
        "b": float(full.params[1]),
        "p_direct": float(full.pvalues[0]),
        "p_b": float(full.pvalues[1]),
    }


# ---- Writing result tables ----
def _safe_sheet(title: str, fallback: str) -> str:
    head = title.split(".")[0].strip().replace(" ", "")
    for ch in '[]:*?/\\':
        head = head.replace(ch, "")
    return head[:31] or fallback


def write_tables_xlsx(path: Path, tables: Iterable[tuple]) -> None:
    """Write (title, headers, rows) triples to one workbook, one sheet per table."""
    from openpyxl import Workbook

    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    for i, (title, headers, rows) in enumerate(tables, 1):
        ws = wb.create_sheet(title=_safe_sheet(title, f"Table{i}"))
        ws.append([title])
        ws.append([str(h) for h in headers])
        for r in rows:
            ws.append(["" if v is None else str(v) for v in r])
    wb.save(path)
