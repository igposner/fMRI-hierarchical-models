# %% ===== CELL 1: IMPORTS =====
# Run once per kernel session. Nothing here depends on the model or the data.

import numpy as np
import matplotlib.pyplot as plt
from cmdstanpy import CmdStanModel

rng = np.random.default_rng(0)


# %% ===== CELL 2: CONFIG + LOAD/PREP DATA =====
# Everything that touches the raw CSVs. Rerun when the window, the exclusion
# list, or the source files change -- not when the model changes.
# Produces: Y, t, scan_patient, scan_run, gender_all, gender_scan, n_* counts.

WINDOW  = 65        # timepoints kept; dip is over by ~TR 30
EXCLUDE = []        # 0-indexed patients to drop, e.g. [20, 61] for stan ids 21/62
VERBOSE = True      # missingness + scan-index detail

RUN_FILES = [f'../data/main_a1run{r}.csv' for r in (1, 2, 3, 4)]
COV_FILE  = '../data/MainStudy_withsexageanxiety.csv'

# --- fMRI timeseries: (run, time, patient) ---
runs = np.stack([np.genfromtxt(f, delimiter=',', skip_header=1, missing_values='NA')
                 for f in RUN_FILES])
n_runs = runs.shape[0]

# R's write.csv wrote row names as an unnamed quoted first column, which parses
# as an all-NaN 66th patient. Dropping it keeps patients aligned with gender.
assert np.isnan(runs[:, :, 0]).all(), "expected an all-NaN row-name column at index 0"
runs = runs[:, :, 1:]

# --- covariates ---
cov = np.genfromtxt(COV_FILE, delimiter=',', skip_header=1)
gender_all, ids = cov[:, 1], cov[:, 0]

# participants scanned on multiple days have blank covariates on extra rows
for i in np.where(np.isnan(gender_all))[0]:
    match = (ids == ids[i]) & ~np.isnan(gender_all)
    assert match.sum() == 1, f"no unique source for patid {ids[i]}"
    gender_all[i] = gender_all[match][0]

assert len(gender_all) == runs.shape[2], "covariate rows != fMRI columns"
assert not np.isnan(gender_all).any(), "some gender data is missing"

# --- window + exclusions ---
runs = runs[:, :WINDOW, :]
if EXCLUDE:
    keep_p = np.setdiff1d(np.arange(runs.shape[2]), EXCLUDE)
    runs, gender_all = runs[:, :, keep_p], gender_all[keep_p]

t = np.arange(runs.shape[1], dtype=float)
n_timepoints, n_patients = runs.shape[1], runs.shape[2]

# --- missingness, evaluated on the analysis window only ---
# all-NaN column -> scan absent, dropped (the ragged case)
# partial NaN    -> scan kept, NaN timepoints dropped by the mask in cell 4
allnan  = np.isnan(runs).all(axis=1)
partial = np.isnan(runs).any(axis=1) & ~allnan
per_patient = (~allnan).sum(axis=0)

# --- scan index: patient-major, so a patient's scans are contiguous ---
scan_cols = [(r, p) for p in range(n_patients)
                    for r in range(n_runs) if not allnan[r, p]]
n_scans      = len(scan_cols)
scan_patient = np.array([p + 1 for (_, p) in scan_cols], dtype=int)
scan_run     = np.array([r + 1 for (r, _) in scan_cols], dtype=int)
Y            = np.column_stack([runs[r, :, p] for (r, p) in scan_cols])
gender_scan  = gender_all[scan_patient - 1]

if VERBOSE:
    for r in range(n_runs):
        print(f"run{r+1}: {allnan[r].sum():3d} missing, {partial[r].sum():3d} partial "
              f"({np.isnan(runs[r][:, partial[r]]).sum()} NaN cells)")
    for k in range(n_runs + 1):
        if (per_patient == k).sum():
            print(f"  {(per_patient == k).sum():3d} patients with {k} scan(s)")
    if (per_patient == 0).any():
        print(f"  WARNING: patients with no scans: {np.where(per_patient == 0)[0] + 1}")
    ragged = [int(p) for p in np.unique(scan_patient) if (scan_patient == p).sum() < n_runs]
    print(f"  patients with <{n_runs} scans: {ragged}")

print(f"{n_patients} patients ({(gender_all > 0).sum()} boys, {(gender_all < 0).sum()} girls), "
      f"{n_scans} scans of {n_runs * n_patients} possible, {n_timepoints} timepoints")

# --- mean signal across all scans, for eyeballing the dip before fitting ---
mean_signal = np.nanmean(Y, axis=1)
sd_signal   = np.nanstd(Y, axis=1)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, mean_signal, color='steelblue', lw=1.5, label='Mean BOLD')
ax.fill_between(t, mean_signal - sd_signal, mean_signal + sd_signal,
                alpha=.3, color='steelblue', label='±1 SD')
ax.axhline(0, color='k', lw=.8, ls='--')
ax.set(xlim=[t[0], t[-1]], xlabel='Time (TRs)', ylabel='BOLD',
       title=f'Mean signal across {n_scans} scans ({n_patients} patients)')
ax.legend(); plt.tight_layout(); plt.show()

# %% ===== CELL 2.5 (OPTIONAL): SUBSET TO N PATIENTS =====
# Fast iteration on a small cohort. Skip this cell for the full run.
# Rebuilds the scan index, so run it BEFORE cell 4 -- and rerun cell 2 first
# if you want to go back to the full cohort.

SUBSET_N = 10       # keep the first N patients

runs        = runs[:, :, :SUBSET_N]
gender_all  = gender_all[:SUBSET_N]
n_patients  = runs.shape[2]

allnan    = np.isnan(runs).all(axis=1)
scan_cols = [(r, p) for p in range(n_patients)
                    for r in range(n_runs) if not allnan[r, p]]
n_scans      = len(scan_cols)
scan_patient = np.array([p + 1 for (_, p) in scan_cols], dtype=int)
scan_run     = np.array([r + 1 for (r, _) in scan_cols], dtype=int)
Y            = np.column_stack([runs[r, :, p] for (r, p) in scan_cols])
gender_scan  = gender_all[scan_patient - 1]

mean_signal = np.nanmean(Y, axis=1)
sd_signal   = np.nanstd(Y, axis=1)

print(f"SUBSET: {n_patients} patients ({(gender_all > 0).sum()} boys, "
      f"{(gender_all < 0).sum()} girls), {n_scans} scans")


# %% ===== CELL 3: COMPILE =====
# Rerun after editing the .stan file. Independent of the data.

STAN_FILE = "singleGamma17.stan"

model = CmdStanModel(stan_file=STAN_FILE, cpp_options={'STAN_THREADS': 'TRUE'})


# %% ===== CELL 4: BUILD stan_data =====
# Flatten scans to long format and mask. obs_patient is derived inside the
# model's transformed data block; the copy here is only for grouping diagnostics.

y_long    = Y.flatten(order='F')
x_long    = np.tile(t, n_scans)
scan_long = np.repeat(np.arange(n_scans) + 1, n_timepoints)

# Drop NaN and t == 0. The vectorized gamma_loc_sigma overload has no x == 0
# guard and the slide helper divides by x, so the t=0 drop is required.
mask = ~np.isnan(y_long) & (x_long > 0)

stan_data = {
    "n_obs":        int(mask.sum()),
    "n_ppl":        n_patients,
    "n_scans":      n_scans,
    "y":            y_long[mask],
    "x":            x_long[mask],
    "scan":         scan_long[mask].astype(int),
    "scan_patient": scan_patient,
    "gender":       gender_all,
}
obs_patient = scan_patient[stan_data["scan"] - 1]

print(f"n_obs={stan_data['n_obs']}, n_scans={n_scans}, n_ppl={n_patients}, "
      f"dropped {(~mask).sum()} rows ({np.isnan(y_long).sum()} NaN, "
      f"{(x_long == 0).sum()} at t=0)")


# %% ===== CELL 5: FIT =====
# adapt_delta held at 0.8 deliberately: raising it would mask divergences.

fit = model.sample(
    data=stan_data,
    chains=4,
    parallel_chains=4,
    iter_sampling=1000,
    iter_warmup=1000,
    show_console=True,
    adapt_delta=0.8,
)

print(fit.diagnose())

# %% ===== CELL 6: EXTRACT DRAWS + RECONSTRUCT CURVES =====
# Silent; builds objects only. Timing is population only, with a per-scan slide
# delta_s (first-order Taylor term). Width goes population -> scan. Depth goes
# population -> patient -> scan.

# OU tail start, must match transformed data in the .stan file. Tail runs to end of scan.
OU_LO = 30

# timing: population peak + per-scan slide
mu_tp_log   = fit.stan_variable("mu_tp_log")              # (D,)
sigma_delta = fit.stan_variable("sigma_delta")            # (D,)   slide spread, TRs
delta_s     = fit.stan_variable("delta_s")                # (D, S) slide, TRs
tp_dip_s    = fit.stan_variable("tp_dip_s")               # (D, S) approx dip time = tp_pop + delta
tp_median   = fit.stan_variable("tp_median")              # (D,)

# width: population -> scan
mu_width_log     = fit.stan_variable("mu_width_log")      # (D,)
sigma_width_scan = fit.stan_variable("sigma_width_scan")  # (D,)  scan-to-scan
width_dip_s      = fit.stan_variable("width_dip_s")       # (D, S) TR scale
c_dip_s          = fit.stan_variable("c_dip_s")           # (D, S) gamma shape
width_median     = fit.stan_variable("width_median")      # (D,)

# amplitude: population -> patient -> scan
mu_beta_log     = fit.stan_variable("mu_beta_log")
beta_gender     = fit.stan_variable("beta_gender")       # LOG RATIO, not a difference
sigma_beta      = fit.stan_variable("sigma_beta")
sigma_beta_scan = fit.stan_variable("sigma_beta_scan")
beta_log        = fit.stan_variable("beta_log")          # (D, P)
beta_s          = fit.stan_variable("beta_s")            # (D, S)
mem_gender      = fit.stan_variable("mem_gender")

# dip-region noise (iid)
sigma_p         = fit.stan_variable("sigma_p")           # (D, P)
mu_log_sigma    = fit.stan_variable("mu_log_sigma")
sigma_log_sigma = fit.stan_variable("sigma_log_sigma")
sigma_median    = fit.stan_variable("sigma_median")

# tail noise (OU marginal SD), independent hierarchy; phi is the sampled per-TR correlation
sigma_out_p         = fit.stan_variable("sigma_out_p")         # (D, P)
mu_log_sigma_out    = fit.stan_variable("mu_log_sigma_out")
sigma_log_sigma_out = fit.stan_variable("sigma_log_sigma_out")
sigma_out_median    = fit.stan_variable("sigma_out_median")
phi                 = fit.stan_variable("phi")                 # (D,)


def gamma_c(loc, sigma):
    """Mirrors gamma_c() in Stan: (location, SD) -> gamma shape parameter c."""
    loc2, sigma2 = loc ** 2, sigma ** 2
    return 0.5 * (loc2 + loc * np.sqrt(loc2 + 4 * sigma2)) / sigma2


def unit_gamma(x, tp, c):
    """Gamma curve normalized to peak exactly 1 at tp. Mirrors gamma_loc_sigma().
    x: (X,)   tp: (D, N)   c: (D, N)   ->  (D, N, X)"""
    tp_, c_, x_ = tp[:, :, None], c[:, :, None], x[None, None, :]
    return np.exp(c_ * (np.log(x_) - np.log(tp_) - x_ / tp_ + 1))


def slid_gamma(x, tp, c, delta):
    """Unit gamma slid by delta TRs via the first-order Taylor term. Mirrors the model block.
    x: (X,)   tp, c, delta: (D, N)   ->  (D, N, X)"""
    f = unit_gamma(x, tp, c)
    g = f * c[:, :, None] * (1 / tp[:, :, None] - 1 / x[None, None, :])
    return f + delta[:, :, None] * g


n_keep = min(200, beta_s.shape[0])   # (200, S, 200) float64 ~ 80 MB per array
keep   = rng.choice(beta_s.shape[0], n_keep, replace=False)
x_plot = np.linspace(0.5, t[-1], 200)          # start > 0; log(0) is -inf

# scan-level curves: what the likelihood predicts. Population timing slid by the
# scan's delta; width and depth come from the scan itself.
tp_scan   = np.repeat(tp_median[keep][:, None], beta_s.shape[1], axis=1)   # (D, S)
mu_curves = -beta_s[keep][:, :, None] * slid_gamma(x_plot, tp_scan, c_dip_s[keep], delta_s[keep])

# patient-level curves: scan effects averaged out. Depth is the patient's own;
# timing and width are POPULATION, since neither has a patient level.
beta_p      = np.exp(beta_log[keep])                        # (D, P)
tp_p        = np.repeat(tp_median[keep][:, None],   beta_p.shape[1], axis=1)
width_p     = np.repeat(width_median[keep][:, None], beta_p.shape[1], axis=1)
c_p         = gamma_c(tp_p, width_p)
mu_curves_p = -beta_p[:, :, None] * unit_gamma(x_plot, tp_p, c_p)

# posterior predictive, POINTWISE. In the dip region each residual is iid
# Normal(0, sigma_p); in the tail it is marginally Normal(0, sigma_out_p)
# under OU. Not valid for joint-path quantities.
tail_plot      = x_plot >= OU_LO                            # (X,)
sigma_scan_dip = sigma_p[keep][:, scan_patient - 1]         # (D, S)
sigma_scan_tl  = sigma_out_p[keep][:, scan_patient - 1]     # (D, S)
sigma_grid     = np.where(tail_plot[None, None, :],
                          sigma_scan_tl[:, :, None],
                          sigma_scan_dip[:, :, None])       # (D, S, X)
y_pred = mu_curves + rng.normal(0.0, 1.0, mu_curves.shape) * sigma_grid

y_plot_mean = mu_curves.mean(axis=0)                        # (S, X)
ppi_lo = np.quantile(y_pred, 0.025, axis=0)
ppi_hi = np.quantile(y_pred, 0.975, axis=0)
# %% ===== CELL 7: DIAGNOSTICS REPORT =====
# All text. Sections: parameter sanity -> identifiability -> scan-level spread
# -> per-patient noise -> variance decomposition -> chain agreement ->
# residual autocorrelation -> run effect -> gender -> PPI coverage.

sig_p_mean   = sigma_p.mean(axis=0)
sig_o_mean   = sigma_out_p.mean(axis=0)
width_s_mean = width_dip_s.mean(axis=0)
tp_p_mean    = tp_median.mean()           # scalar: no patient timing level
w_p_mean     = width_median.mean()        # scalar: no patient width level
tp_s_mean    = tp_dip_s.mean(axis=0)
delta_mean   = delta_s.mean(axis=0)
boys, girls  = gender_all > 0, gender_all < 0
phi_hat      = phi.mean()                 # posterior mean, tail only

print("=== parameters ===")
print(f"tp_median     mean={tp_median.mean():7.3f}  [{np.quantile(tp_median,.025):6.3f},"
      f" {np.quantile(tp_median,.975):6.3f}]   (pooled fit gave 10.28)")
print(f"tp_dip_s      min={tp_s_mean.min():7.3f}  median={np.median(tp_s_mean):7.3f}"
      f"  max={tp_s_mean.max():7.3f}   (approx: tp_pop + delta)")
print(f"  below 4.2 {np.sum(tp_s_mean < 4.2):3d} scans"
      f"   above 27.5 {np.sum(tp_s_mean > 27.5):3d} scans  of {n_scans}")
print(f"width_median  mean={width_median.mean():7.3f}  [{np.quantile(width_median,.025):6.3f},"
      f" {np.quantile(width_median,.975):6.3f}]")
print(f"width_dip_s   min={width_s_mean.min():7.3f}  median={np.median(width_s_mean):7.3f}"
      f"  max={width_s_mean.max():7.3f}")
print(f"c_dip_s       min={c_dip_s.mean(0).min():9.2f}  mean={c_dip_s.mean():9.2f}"
      f"  max={c_dip_s.mean(0).max():9.2f}")
print(f"beta_s        min={beta_s.min():7.3f}  mean={beta_s.mean():7.3f}  max={beta_s.max():7.3f}")
print(f"pop depth (exp mu_beta_log) = {np.exp(mu_beta_log).mean():.2f} BOLD")
print(f"phi           mean={phi_hat:.3f}  [{np.quantile(phi,.025):.3f}, {np.quantile(phi,.975):.3f}]"
      f"   (SAMPLED, tail only; prior beta(2,2))")
print(f"  -> implied OU timescale ell = {-1/np.log(phi_hat):.1f} TR")

print("\n=== identifiability ===")
print("per-parameter posterior SD vs the population SD it was drawn from.")
print("ratio near 1 = data adds nothing, parameter is sampling its prior.")
for lab, pat, pop in [("delta_s   (scan)   ", delta_s,    sigma_delta),
                      ("beta_log  (patient)", beta_log,   sigma_beta)]:
    post_sd = np.median(pat.std(axis=0))
    print(f"{lab}  post sd {post_sd:.3f}  vs sigma {pop.mean():.3f}"
          f"  ratio {post_sd / pop.mean():.2f}"
          f"   | fitted spread {pat.mean(axis=0).std():.3f}")
print("NB patient levels for tp and width were REMOVED: ratios 1.27 and 1.19,")
print("   fitted spreads 0.017 and 0.026 across 65 patients. Depth is the only")
print("   patient level left, kept because beta_gender sits on it.")

print("\n=== scan-level spread ===")
print(f"sigma_delta       mean={sigma_delta.mean():.3f} TR  "
      f"[{np.quantile(sigma_delta,.025):.3f}, {np.quantile(sigma_delta,.975):.3f}]"
      f"   (prior half-normal(0, 5))")
print(f"delta_s (posterior means): min={delta_mean.min():+.2f}  median={np.median(delta_mean):+.2f}"
      f"  max={delta_mean.max():+.2f} TR")
frac3, frac5 = (np.abs(delta_mean) > 3).mean(), (np.abs(delta_mean) > 5).mean()
print(f"  |delta| > 3 TR: {(np.abs(delta_mean) > 3).sum():3d} scans ({100*frac3:.0f}%)"
      f"   |delta| > 5 TR: {(np.abs(delta_mean) > 5).sum():3d} scans ({100*frac5:.0f}%)")
if frac5 > 0.10:
    print("  WARNING: many large slides. The Taylor term is only a slide for small delta;")
    print("           large values mean it is being used as a shape fixer (likely the overshoot).")
print(f"sigma_width_scan  mean={sigma_width_scan.mean():.4f}   (was 0.351 WITH a patient level)")
print(f"sigma_beta_scan   mean={sigma_beta_scan.mean():.4f}   (was 1.19 WITHOUT scan timing)")
print(f"  -> {100*(np.exp(sigma_beta_scan.mean())-1):.0f}% depth variation at 1sd."
      f" fMRI test-retest literature is 14-23% between sessions.")

print("\n=== per-patient noise ===")
print(f"DIP REGION TR < {OU_LO} (iid):")
print(f"  sigma_median     mean={sigma_median.mean():6.3f}  [{np.quantile(sigma_median,.025):6.3f},"
      f" {np.quantile(sigma_median,.975):6.3f}]   (pooled-sigma fit gave 1.83)")
print(f"  sigma_log_sigma  mean={sigma_log_sigma.mean():6.3f} -> "
      f"{np.exp(sigma_log_sigma.mean()):.2f}x noise ratio at 1sd")
print(f"  sigma_p          min={sig_p_mean.min():6.3f}  median={np.median(sig_p_mean):6.3f}"
      f"  max={sig_p_mean.max():6.3f}  ratio={sig_p_mean.max()/sig_p_mean.min():.2f}x")
order = np.argsort(sig_p_mean)
print(f"  quietest: {[f'p{p+1}={sig_p_mean[p]:.2f}' for p in order[:5]]}")
print(f"  noisiest: {[f'p{p+1}={sig_p_mean[p]:.2f}' for p in order[-5:][::-1]]}")
print(f"TAIL TR >= {OU_LO} (OU):")
print(f"  sigma_out_median     mean={sigma_out_median.mean():6.3f}  "
      f"[{np.quantile(sigma_out_median,.025):6.3f}, {np.quantile(sigma_out_median,.975):6.3f}]"
      f"   (prior median 2.7)")
print(f"  sigma_log_sigma_out  mean={sigma_log_sigma_out.mean():6.3f} -> "
      f"{np.exp(sigma_log_sigma_out.mean()):.2f}x noise ratio at 1sd")
print(f"  sigma_out_p          min={sig_o_mean.min():6.3f}  median={np.median(sig_o_mean):6.3f}"
      f"  max={sig_o_mean.max():6.3f}")
ratio_p = sig_o_mean / sig_p_mean
print("TAIL / DIP REGION:")
print(f"  population  {(sigma_out_median / sigma_median).mean():.2f}x  "
      f"[{np.quantile(sigma_out_median / sigma_median,.025):.2f},"
      f" {np.quantile(sigma_out_median / sigma_median,.975):.2f}]")
print(f"  per patient median {np.median(ratio_p):.2f}x  range {ratio_p.min():.2f}x to {ratio_p.max():.2f}x"
      f"  ({np.sum(ratio_p < 1)} patients quieter in tail)")
print(f"  corr(sigma_p, sigma_out_p) across patients = {np.corrcoef(sig_p_mean, sig_o_mean)[0,1]:+.2f}"
      f"   (high = noisy in dip region also noisy in tail)")

print("\n=== variance decomposition ===")
print("between/within split a fixed total, so they trade off. Strong negative")
print("correlation = ridge (data can't separate them); two clusters = bimodal.")
print("tp and width are omitted: no between-patient level to decompose.")
r    = np.corrcoef(sigma_beta, sigma_beta_scan)[0, 1]
frac = sigma_beta_scan.mean() / (sigma_beta_scan.mean() + sigma_beta.mean())
print(f"beta   between={sigma_beta.mean():.4f}  within={sigma_beta_scan.mean():.4f}"
      f"  within/total={frac:.2f}  corr={r:+.3f}"
      f"  P(within<0.01)={(sigma_beta_scan < 0.01).mean():.3f}")

print("\n=== chain agreement on population means ===")
d = fit.draws_pd()
for v in ["mu_tp_log", "sigma_delta", "mu_width_log", "sigma_width_scan",
          "mu_beta_log", "sigma_beta", "sigma_beta_scan", "mu_log_sigma",
          "mu_log_sigma_out", "phi"]:
    cm = d.groupby("chain__")[v].mean().values
    print(f"{v:17s} {np.round(cm, 4)}   within-chain sd {d[v].std():.4f}")

div = d["divergent__"].values.astype(bool)
if div.sum():
    print(f"\ndivergences by chain: {d.groupby('chain__')['divergent__'].sum().values}")
    for v in ["sigma_delta", "sigma_width_scan", "sigma_beta", "sigma_beta_scan",
              "sigma_log_sigma", "sigma_log_sigma_out", "phi"]:
        print(f"  {v:20s} divergent {d[v][div].mean():.4f}  vs clean {d[v][~div].mean():.4f}")

print("\n=== residual autocorrelation ===")
print(f"TAIL TR >= {OU_LO}: raw residuals SHOULD stay correlated under OU.")
print("The innovations (residual minus its OU prediction, standardized) should be near 0.")
print(f"DIP REGION (TR < {OU_LO}): modelled as iid, so raw lag-1 here shows how wrong that is.")
acs_tail, acs_u, acs_dip = [], [], []
for s in range(n_scans):
    m  = stan_data["scan"] == s + 1
    xs = stan_data["x"][m]
    rs = stan_data["y"][m] - np.interp(xs, x_plot, y_plot_mean[s])
    w  = xs >= OU_LO
    xw, rw = xs[w], rs[w]
    if rw.size > 10:
        acs_tail.append(np.corrcoef(rw[:-1], rw[1:])[0, 1])
        rho = phi_hat ** np.diff(xw)                        # phi^dt, handles censored gaps
        u   = (rw[1:] - rho * rw[:-1]) / np.sqrt(1 - rho**2)
        acs_u.append(np.corrcoef(u[:-1], u[1:])[0, 1])
    rd = rs[~w]
    if rd.size > 10:
        acs_dip.append(np.corrcoef(rd[:-1], rd[1:])[0, 1])
acs_tail, acs_u, acs_dip = np.array(acs_tail), np.array(acs_u), np.array(acs_dip)
print(f"tail raw lag-1:          mean {acs_tail.mean():.3f}  median {np.median(acs_tail):.3f}  "
      f"[q10 {np.quantile(acs_tail,.1):.3f}, q90 {np.quantile(acs_tail,.9):.3f}]")
print(f"tail innovation lag-1:   mean {acs_u.mean():.3f}  median {np.median(acs_u):.3f}  "
      f"[q10 {np.quantile(acs_u,.1):.3f}, q90 {np.quantile(acs_u,.9):.3f}]")
if abs(np.median(acs_u)) > 0.1:
    print("  WARNING: innovations still correlated. The OU cannot match the")
    print("           short-lag smoothness of the noise.")
print(f"dip region raw lag-1:    mean {acs_dip.mean():.3f}  median {np.median(acs_dip):.3f}  "
      f"[q10 {np.quantile(acs_dip,.1):.3f}, q90 {np.quantile(acs_dip,.9):.3f}]")
n_win = int(t[-1] - OU_LO + 1)
print(f"  -> phi implies effective n ~ {n_win*(1-phi_hat)/(1+phi_hat):.1f} "
      f"of {n_win} tail timepoints per scan")

print("\n=== run effect (open question for Kay) ===")
b_s_mean = beta_s.mean(axis=0)
for r in np.unique(scan_run):
    m = scan_run == r
    print(f"  run {r}: n={m.sum():3d}  depth {b_s_mean[m].mean():6.3f}"
          f"  width {width_s_mean[m].mean():6.3f}  tp {tp_s_mean[m].mean():6.2f}")
r3 = np.array([b_s_mean[(scan_patient==p) & (scan_run==3)].mean() -
               b_s_mean[(scan_patient==p) & (scan_run!=3)].mean()
               for p in np.unique(scan_patient)])
print(f"  per-patient (run3 - others): mean {np.nanmean(r3):+.3f}"
      f"  frac negative {np.nanmean(r3 < 0):.2f}")

print("\n=== gender (multiplicative on amplitude) ===")
pct = 100 * (np.exp(beta_gender) - 1)
print(f"beta_gender  mean={beta_gender.mean():7.3f}  sd={beta_gender.std():6.3f}"
      f"  [{np.quantile(beta_gender,.025):7.3f}, {np.quantile(beta_gender,.975):7.3f}]")
print(f"  -> boys dip {pct.mean():+.1f}% deeper "
      f"[{np.quantile(pct,.025):+.1f}%, {np.quantile(pct,.975):+.1f}%], "
      f"P(>0)={(beta_gender > 0).mean():.3f}")
print(f"mem_gender   mean={mem_gender.mean():7.3f}  "
      f"[{np.quantile(mem_gender,.025):7.3f}, {np.quantile(mem_gender,.975):7.3f}] BOLD")
print(f"compare against sigma_beta={sigma_beta.mean():.3f}, not against zero")
print(f"{boys.sum()} boys / {girls.sum()} girls; scans "
      f"{(gender_scan > 0).sum()} / {(gender_scan < 0).sum()}")
print("NB mu_beta_log is the MIDPOINT of the groups, not the cohort average --")
print("   with unequal group sizes these differ. (open question for Kay)")
print("NB mem_gender is a difference of MEDIANS. The difference of means is")
print("   larger by exp(sigma_beta_scan^2/2). (open question for Kay)")
print(f"NB OU covers the tail (TR >= {OU_LO}) only; the dip region is iid, so")
print("   intervals there are too narrow for now.")

print("\n=== PPI coverage ===")
cov_in, tot_in   = np.zeros(n_patients), np.zeros(n_patients)
cov_out, tot_out = np.zeros(n_patients), np.zeros(n_patients)
for s in range(n_scans):
    m = stan_data["scan"] == s + 1
    x_obs, y_obs = stan_data["x"][m], stan_data["y"][m]
    inside_band = ((y_obs >= np.interp(x_obs, x_plot, ppi_lo[s])) &
                   (y_obs <= np.interp(x_obs, x_plot, ppi_hi[s])))
    w = x_obs < OU_LO                                       # dip region
    p = scan_patient[s] - 1
    cov_in[p]  += inside_band[w].sum();  tot_in[p]  += w.sum()
    cov_out[p] += inside_band[~w].sum(); tot_out[p] += (~w).sum()
quiet = sig_p_mean < np.median(sig_p_mean)
for lab, c, n in [("dip region", cov_in, tot_in), ("tail      ", cov_out, tot_out)]:
    frac_p = c / np.maximum(n, 1)
    print(f"{lab} {c.sum()/n.sum():.3f} inside the 95% band  "
          f"(quiet half {frac_p[quiet].mean():.3f}, noisy half {frac_p[~quiet].mean():.3f})")
# %% ===== CELL 7.5: R-HAT TRIAGE =====
# Which R-hat flags actually matter. Population: chain-mean spread vs posterior sd.
# Scan level: flag counts and timing mode switching. Amplitude: whether the
# switching scans move the depth read or the gender comparison.

summ = fit.summary()
rh   = summ["R_hat"]
ess  = summ["ESS_bulk"] if "ESS_bulk" in summ.columns else summ.get("N_Eff")
d    = fit.draws_pd()

POP = ["mu_tp_log", "sigma_tp_scan", "sigma_delta", "tp_median",
       "mu_width_log", "sigma_width_scan", "width_median",
       "mu_beta_log", "sigma_beta", "sigma_beta_scan", "beta_gender", "mem_gender",
       "mu_log_sigma", "sigma_log_sigma", "mu_log_sigma_out", "sigma_log_sigma_out", "phi"]

def verdict(r, spread):
    if r < 1.01:      return "ok"
    if spread < 0.5:  return "minor (chains within half a posterior sd)"
    if spread < 1.0:  return "moderate"
    return "PROBLEM (chains disagree by more than a posterior sd)"

print("=== R-hat triage: population parameters ===")
print(f"{'param':20s} {'R_hat':>6s} {'ESS':>6s}  {'spread/sd':>9s}  chain means  ->  verdict")
for v in POP:
    if v not in d.columns:
        continue
    cm = d.groupby("chain__")[v].mean().values
    sd = d[v].std()
    spread = (cm.max() - cm.min()) / sd if sd > 0 else 0.0
    e = ess[v] if ess is not None else np.nan
    print(f"{v:20s} {rh[v]:6.3f} {e:6.0f}  {spread:9.2f}  {np.round(cm, 3)}  ->  {verdict(rh[v], spread)}")

print("\n=== R-hat triage: scan-level groups ===")
for g in ["tp_log_s", "delta_s", "tp_dip_s", "width_dip_s", "beta_s", "beta_log"]:
    idx = [i for i in rh.index if i.startswith(g + "[")]
    if not idx:
        continue
    r = rh[idx]
    print(f"{g:12s} n={len(r):3d}  >1.01: {(r > 1.01).sum():3d}  >1.05: {(r > 1.05).sum():3d}"
          f"  >1.10: {(r > 1.10).sum():3d}  max {r.max():.2f}")

# timing mode switching: how far apart the chains put each scan's dip
tp_cols = [c for c in d.columns if c.startswith("tp_dip_s[")]
cm_tp   = d.groupby("chain__")[tp_cols].mean()
gap     = (cm_tp.max() - cm_tp.min()).values              # per scan, TR
print(f"\ntiming: chains disagree on a scan's dip time by  >2 TR: {(gap > 2).sum()}"
      f"   >5 TR: {(gap > 5).sum()}   >15 TR: {(gap > 15).sum()}   (of {len(gap)})")
worst = np.argsort(gap)[::-1][:10]
print("  worst scans (stan id: gap in TR):", [f"{s+1}:{gap[s]:.0f}" for s in worst])

print("\n=== does it matter for amplitude? ===")
bls  = fit.stan_variable("beta_log_s")                     # (D, S)
flag = gap > 5                                             # mode-switching scans
pop_all, pop_keep = bls.mean(axis=1), bls[:, ~flag].mean(axis=1)
print(f"mean scan log-depth, all scans:            {pop_all.mean():+.3f}  "
      f"[{np.quantile(pop_all, .025):+.3f}, {np.quantile(pop_all, .975):+.3f}]")
print(f"mean scan log-depth, w/o {flag.sum():3d} switching:    {pop_keep.mean():+.3f}  "
      f"[{np.quantile(pop_keep, .025):+.3f}, {np.quantile(pop_keep, .975):+.3f}]")
shift = pop_all.mean() - pop_keep.mean()
print(f"  -> switching scans shift the depth read by {100 * (np.exp(shift) - 1):+.1f}%")

def gdiff(mask):
    return bls[:, mask & (gender_scan > 0)].mean(1) - bls[:, mask & (gender_scan < 0)].mean(1)
ga, gk = gdiff(np.ones_like(flag, bool)), gdiff(~flag)
print(f"boy-girl log-depth (scan average), all: {ga.mean():+.3f}  [{np.quantile(ga, .025):+.3f}, {np.quantile(ga, .975):+.3f}]")
print(f"boy-girl log-depth, w/o switching:     {gk.mean():+.3f}  [{np.quantile(gk, .025):+.3f}, {np.quantile(gk, .975):+.3f}]")

print("\nRead: if population verdicts are ok/minor AND the depth shift is small (under ~5%)")
print("      AND the gender difference barely moves, the R-hat flags don't matter for amplitude.")
# %% ===== CELL 8: FIGURES =====
# 1 observed mean  2 noise  3 scan-level spreads  4 gender posteriors
# 5 dip by gender  6 example patients  7 population curve  8 residual
# 9 fitted vs empirical timing  10 fitted vs empirical depth  11 per-scan slides

mean_signal = np.nanmean(Y, axis=1)
sd_signal   = np.nanstd(Y, axis=1)

mu_pop     = mu_curves.mean(axis=1)                          # (D, X)
sigma_pop  = sigma_grid.mean(axis=1) / np.sqrt(n_scans)      # (D, X), region-specific
y_pop_pred = mu_pop + rng.normal(0.0, 1.0, mu_pop.shape) * sigma_pop
pop_mean   = mu_pop.mean(axis=0)

PATIENTS_TO_SHOW = [1, 3, 6, 9]      # stan patient ids

# --- 1. observed mean signal ---
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, mean_signal, color='steelblue', lw=1.5, label='Mean BOLD')
ax.fill_between(t, mean_signal - sd_signal, mean_signal + sd_signal,
                alpha=.3, color='steelblue', label='±1 SD')
ax.axhline(0, color='k', lw=.8, ls='--')
ax.axvspan(OU_LO, t[-1], color='grey', alpha=.1, label=f'OU tail TR >= {OU_LO}')
ax.set(xlim=[t[0], t[-1]], xlabel='Time (TRs)', ylabel='BOLD',
       title=f'Mean signal across {n_scans} scans ({n_patients} patients)')
ax.legend(); plt.tight_layout(); plt.show()

# --- 2. per-patient noise, dip region vs tail ---
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), dpi=110)
bins = np.linspace(min(sig_p_mean.min(), sig_o_mean.min()),
                   max(sig_p_mean.max(), sig_o_mean.max()), 30)
axes[0].hist(sig_p_mean, bins=bins, color="C0", alpha=.7, label="dip region (sigma_p, iid)")
axes[0].hist(sig_o_mean, bins=bins, color="C1", alpha=.7, label="tail (sigma_out_p, OU)")
axes[0].set(xlabel="noise SD (posterior mean)", ylabel="patients"); axes[0].legend(fontsize=8)
axes[1].scatter(sig_p_mean, sig_o_mean, s=14, alpha=.6, color="C2")
lim = [0, max(sig_p_mean.max(), sig_o_mean.max()) * 1.05]
axes[1].plot(lim, lim, "k--", lw=.8, label="equal")
axes[1].set(xlim=lim, ylim=lim, xlabel="sigma_p (dip region)", ylabel="sigma_out_p (tail)",
            title=f"corr {np.corrcoef(sig_p_mean, sig_o_mean)[0,1]:+.2f}")
axes[1].legend(fontsize=8)
axes[2].hist(sigma_log_sigma, bins=60, color="C0", alpha=.6, label="dip region")
axes[2].hist(sigma_log_sigma_out, bins=60, color="C1", alpha=.6, label="tail")
axes[2].set(xlabel="sigma_log_sigma (between-patient noise spread)", ylabel="posterior draws")
axes[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

# --- 3. scan-level spreads. Only amplitude still has a between level, so only
#        it gets a scatter; width and the timing slide are shown on their own.
fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=110)
axes[0].scatter(sigma_beta, sigma_beta_scan, s=2, alpha=.15, color="C0")
axes[0].set(xlabel="sigma_beta (between)", ylabel="sigma_beta_scan (within)",
            title="amplitude")
axes[1].hist(sigma_width_scan, bins=60, color="C1", alpha=.8)
axes[1].axvline(0.3, color="k", ls="--", lw=1, label="prior scale")
axes[1].set(xlabel="sigma_width_scan", ylabel="posterior draws",
            title="width  (scan only; prior normal(0, 0.3))")
axes[1].legend(fontsize=8)
axes[2].hist(sigma_delta, bins=60, color="C2", alpha=.8)
axes[2].set(xlabel="sigma_delta (TR)", ylabel="posterior draws",
            title="timing slide spread  (prior half-normal(0, 5))")
plt.tight_layout(); plt.show()

# --- 4. gender posteriors ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3))
axes[0].hist(beta_gender, bins=60, color="C0", alpha=.8); axes[0].axvline(0, color="k", ls="--", lw=1)
axes[0].set(xlabel="beta_gender (log boy/girl ratio)", ylabel="posterior draws")
axes[1].hist(mem_gender, bins=60, color="C0", alpha=.8); axes[1].axvline(0, color="k", ls="--", lw=1)
axes[1].set(xlabel="mem_gender (boy - girl depth, BOLD)")
plt.tight_layout(); plt.show()

# --- 5. dip by gender, patient level (no observation noise) ---
# Patients now differ ONLY in depth, so these curves differ only in scale.
plt.figure(figsize=(8, 4), dpi=120)
for sel, lab, col in [(boys, "boys", "C0"), (girls, "girls", "C3")]:
    if sel.sum() == 0:
        continue
    dips = mu_curves_p[:, sel, :].mean(axis=1)
    plt.plot(x_plot, dips.mean(axis=0), color=col, lw=2, label=f"{lab} (n={sel.sum()})")
    plt.fill_between(x_plot, np.quantile(dips, .025, axis=0),
                     np.quantile(dips, .975, axis=0), color=col, alpha=.2)
plt.axhline(0, color="k", ls="--", lw=.8)
plt.axvline(tp_p_mean, color="grey", ls=":", lw=.8)
plt.xlabel("time (TR)"); plt.ylabel("BOLD"); plt.title("dip curve by gender (patient level)")
plt.legend(fontsize=8); plt.tight_layout(); plt.show()

# --- 6. example patients, each scan with its own fit ---
# No averaging of scans that peak at different times. x limited to the dip.
fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
for ax, stan_p in zip(axes.flat, PATIENTS_TO_SHOW):
    for k, s in enumerate(np.where(scan_patient == stan_p)[0]):
        m = stan_data["scan"] == s + 1
        ax.scatter(stan_data["x"][m], stan_data["y"][m], s=8, color=f"C{k}", alpha=.30)
        ax.plot(x_plot, y_plot_mean[s], color=f"C{k}", lw=1.3,
                label=f"run {scan_run[s]}: d={beta_s[:, s].mean():.2f}, "
                      f"tp={tp_s_mean[s]:.1f}, w={width_s_mean[s]:.2f}")
    ax.plot(x_plot, mu_curves_p[:, stan_p - 1, :].mean(axis=0),
            color="k", ls="--", lw=2, label="patient level (pop tp & width)")
    ax.axhline(0, color="k", ls="--", lw=.8)
    ax.axvspan(OU_LO, t[-1], color="grey", alpha=.08)
    ax.set(xlim=(0, 32), xlabel="time (TR)", ylabel="BOLD",
           title=f"Patient {stan_p} ({(scan_patient == stan_p).sum()} scans, "
                 f"depth={np.exp(beta_log[:, stan_p-1]).mean():.2f}, "
                 f"sigma dip/tail={sig_p_mean[stan_p-1]:.2f}/{sig_o_mean[stan_p-1]:.2f})")
    ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# --- 7. population mean curve ---
plt.figure(figsize=(9, 4))
plt.plot(x_plot, pop_mean, color="C0", lw=2, label="population mean (avg of scans)")
plt.fill_between(x_plot, np.quantile(y_pop_pred, .025, axis=0),
                 np.quantile(y_pop_pred, .975, axis=0), color="C0", alpha=.25, label="95% PPI")
plt.plot(t, mean_signal, color="k", lw=1, ls="--", alpha=.7, label="observed mean")
plt.axhline(0, color="k", ls="--", lw=.8)
plt.axvspan(OU_LO, t[-1], color="grey", alpha=.08)
plt.xlabel("time"); plt.ylabel("BOLD"); plt.title("Population mean curve")
plt.legend(); plt.tight_layout(); plt.show()

# --- 8. residual ---
# A single gamma decays monotonically and cannot produce the positive overshoot
# around TR 25-60. Past TR 30 that residual lands in the OU tail noise
# (sigma_out_p); TR 25-30 is in the iid dip region, so that part lands in sigma_p.
plt.figure(figsize=(9, 3))
plt.plot(t, mean_signal - np.interp(t, x_plot, pop_mean), color="C3", lw=1)
plt.axhline(0, color="k", ls="--", lw=.8)
plt.axvspan(25, 60, color="grey", alpha=.15, label="unmodelled overshoot")
plt.axvline(OU_LO, color="k", ls=":", lw=1, label=f"OU tail start TR {OU_LO}")
plt.xlabel("time (TR)"); plt.ylabel("observed - fitted")
plt.legend(fontsize=8); plt.tight_layout(); plt.show()

# --- 9. fitted vs empirical timing, per scan ---
# Empirical trough restricted to TR 4-30: over the full window the global
# minimum finds slow baseline wander rather than the response.
from scipy.ndimage import uniform_filter1d

trough_t  = np.full(n_scans, np.nan)
emp_depth = np.full(n_scans, np.nan)
for s in range(n_scans):
    m = (stan_data["scan"] == s + 1) & (stan_data["x"] >= 4) & (stan_data["x"] <= 30)
    xs, ys = stan_data["x"][m], stan_data["y"][m]
    if xs.size >= 15:
        sm = uniform_filter1d(ys, size=5, mode="nearest")
        trough_t[s]  = xs[np.argmin(sm)]
        emp_depth[s] = -sm.min()

ok = np.isfinite(trough_t) & (trough_t > 5) & (trough_t < 29)   # drop window-edge hits

fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
axes[0].hist(trough_t[ok], bins=20, color="grey", alpha=.6, label="empirical, per scan")
axes[0].hist(tp_s_mean, bins=25, color="C2", alpha=.7, label="fitted, per scan")
axes[0].axvline(tp_p_mean, color="k", ls="--", lw=1, label="population")
axes[0].set(xlabel="dip time (TR)", ylabel="count"); axes[0].legend(fontsize=8)

axes[1].scatter(trough_t[ok], tp_s_mean[ok], s=12, alpha=.5, color="C2")
lim = [min(trough_t[ok].min(), tp_s_mean.min()) - 1,
       max(trough_t[ok].max(), tp_s_mean.max()) + 1]
axes[1].plot(lim, lim, color="k", ls="--", lw=.8)
axes[1].set(xlim=lim, ylim=lim, xlabel="empirical trough (per scan)",
            ylabel="fitted tp_dip_s (tp_pop + delta)",
            title=f"corr {np.corrcoef(trough_t[ok], tp_s_mean[ok])[0,1]:+.2f}  "
                  f"(n={ok.sum()} of {n_scans})")
plt.tight_layout(); plt.show()

# --- 10. fitted vs empirical depth, per scan ---
# The direct check on the quantity the model exists to estimate. NB both
# measures read the same noisy trough, so some agreement is shared error.
b_s_mean = beta_s.mean(axis=0)
okd = np.isfinite(emp_depth)
plt.figure(figsize=(5.5, 5), dpi=120)
plt.scatter(emp_depth[okd], b_s_mean[okd], s=14, alpha=.5, color="C0")
lim = [0, np.nanpercentile(np.r_[emp_depth[okd], b_s_mean[okd]], 99) * 1.1]
plt.plot(lim, lim, "k--", lw=.8)
plt.xlim(lim); plt.ylim(lim)
plt.xlabel("empirical trough depth"); plt.ylabel("fitted beta_s")
plt.title(f"corr {np.corrcoef(emp_depth[okd], b_s_mean[okd])[0,1]:+.2f}")
plt.tight_layout(); plt.show()

# --- 11. per-scan slides ---
# The check on the Taylor term: most |delta| should sit within ~3 TR. A heavy
# tail past 5 TR means delta is acting as a shape fixer, not a slide.
plt.figure(figsize=(8, 3.5), dpi=120)
plt.hist(delta_mean, bins=40, color="C2", alpha=.8)
for v in (-5, -3, 3, 5):
    plt.axvline(v, color="k", ls="--" if abs(v) == 3 else ":", lw=1)
plt.xlabel("delta_s posterior mean (TR, + = later)"); plt.ylabel("scans")
plt.title(f"per-scan slides  (|delta|>3: {(np.abs(delta_mean) > 3).sum()},"
          f"  |delta|>5: {(np.abs(delta_mean) > 5).sum()} of {n_scans})")
plt.tight_layout(); plt.show()
# %% ===== CELL 9 (OPTIONAL): PRIOR CALIBRATION =====
# Reads tp / depth / width off the mean curve to set population priors. Run
# ONLY when the analysis window or cohort changes -- the numbers get hand-copied
# into the .stan file, so this is not part of the fit loop.

dip_i     = np.nanargmin(mean_signal)
depth_emp = abs(mean_signal[dip_i])
finite    = np.isfinite(mean_signal)
ms_f, t_f = mean_signal[finite], t[finite]
half      = mean_signal[dip_i] / 2.0
# restrict to finite points first: sign(NaN) propagates through diff and fakes
# a crossing at t=0, which inflates the FWHM
crossings = np.where(np.diff(np.sign(ms_f - half)))[0]

print(f"empirical dip at t={t[dip_i]:.0f} TR, depth {mean_signal[dip_i]:.4f}")
print(f"  -> tp_dip       ~ normal({t[dip_i]:.0f}, 3)")
print(f"  -> mu_beta_log  ~ normal({np.log(depth_emp):.2f}, 0.5)")
print(f"  half-depth {half:.3f}, crossings at TR {np.round(t_f[crossings], 1)}")
if len(crossings) >= 2:
    fwhm = t_f[crossings[-1]] - t_f[crossings[0]]
    print(f"  FWHM ~ {fwhm:.1f} TR")
    print(f"  -> mu_width_log ~ normal({np.log(fwhm / 2.35):.2f}, 0.3)   "
          f"(exp = {fwhm/2.35:.1f} TR)")
    if len(crossings) > 2:
        print("  NB >2 crossings -- FWHM uses first and last, may overstate width")
else:
    print("  could not locate two half-depth crossings; set width by eye")