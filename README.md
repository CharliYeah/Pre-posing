# Pre-publication privacy management on social media

Replication data and analysis code for a 2 (withdrawal control: strong vs. weak) × 4
(information type: affect / identity / location / relationship) between-subjects experiment
on how platform withdrawal control and content type shape users' pre-publication
management strategies (post as-is, restrict audience, edit, ephemeral, abstain).

The dependent variable is the discrete management strategy a participant actually chose.
Descriptive tables keep all five options; the models collapse them to three ordered levels —
post as-is < adjusted (restrict / edit / ephemeral) < abstain — because the three middle
options act on different dimensions and cannot be strength-ordered (an a priori construct
decision, not a data-driven one). Perceived privacy risk, anticipated regret, and perceived
benefit are the mediating appraisals.

## What's here

```
data/
  survey_data_anonymized.xlsx     # main study, N = 1500 (1468 valid); identifiers removed
  pretest_data_anonymized.xlsx    # scale-development pre-test, N = 231; identifiers removed
src/
  00_utils.py                     # shared functions (cleaning, reliability, CFA, ordinal mediation, xlsx writer)
  01_data_cleaning.py             # careless-response screening + sample demographics (Table 1)
  02_baseline_equivalence.py      # randomization balance on demographics (Table 2)
  03_manipulation_check.py        # manipulation check + ecological validity (Tables 3-4)
  04_reliability_validity.py      # three-factor CFA, reliability, HTMT (Tables 5-6)
  05_main_effects_ttest.py        # withdrawal-control t tests (Table 7)
  06_information_type_anova.py    # information-type ANOVA (Tables 8a-8b)
  07_mediation.py                 # ordinal logit + KHB mediation, multinomial robustness (Tables 9-10)
  08_moderated_mediation.py       # moderated mediation, index (Table 11)
  09_robustness.py                # by-information-type robustness (Table 12)
  pretest_validation.py           # pre-test: manipulation check, scale reliability, correlations
results/                          # one xlsx per stage, created on run
requirements.txt
```

Stages are independent; each reads the data and writes its table(s) to `results/`. They
share `00_utils.py`, which is loaded by path because of the numeric filename prefix.

The pre-test (N = 231) checked the manipulation and the three scales before the main study:
Cohen's *d* = 2.77 for the manipulation, α = .937/.951/.914 for risk, regret, and benefit.

## Running it

```bash
pip install -r requirements.txt
python run_all.py
```

The final confidence intervals use 5,000 bootstrap resamples, following common practice for
indirect-effect inference (Preacher & Hayes, 2008; Hayes, 2018). The fixed seed is 42. The
seed's numeric size has no effect on runtime; runtime is driven by the number of resamples and
ordinal-model fits. Set `ANALYSIS_JOBS` to control parallel workers. `BOOT_MAIN` and `BOOT_SUB`
may be set as environment variables for a diagnostic run, but published results use 5,000.

## Data

Collected through a survey panel. Direct and quasi-identifiers (session/user IDs, timestamps,
IP, geolocation, province/city, device/browser strings) are removed; condition, coarse
demographics, and item responses are kept. Column names are the original Chinese item
wordings; the `COL` map in `00_utils.py` translates them. The first row is the platform
sub-header (`iloc[1:]`).

## Method notes

- Careless-response screening uses within-person consistency across three synonymous filler
  items rather than a substantive cutoff, so no participant is excluded on a trait relevant
  to the constructs.
- The strategy outcome is the three-level ordinal variable described above; effects are
  reported as odds ratios. A multinomial logit (no ordering assumption) is included as a
  robustness check.
- The indirect effect uses the KHB decomposition to avoid the rescaling problem that makes
  logit coefficients non-comparable across nested models.
- The code reports successful bootstrap fits and stops if more than 5% fail to converge.

## License

Code released under the MIT License (see `LICENSE`). The dataset is shared for
non-commercial academic replication.
