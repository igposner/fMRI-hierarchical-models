//TRYING CLAUDE DERIVATIVE MODEL
functions {
  // Gamma distribution-shaped curve with mode (peak) at (x, y) = (loc, 1) and
  // standard deviation sigma. Both loc and sigma must be > 0. Note that the
  // curve is *not* a valid statistical distribution because its integral is not
  // guaranteed to be 1. To obtain a curve with peak at y = A, simply multiply
  // the returned value by A. See also gamma_c() to compute the required
  // argument c from loc and sigma.
  real gamma_loc_sigma(real x, real loc, real c) {
    if (x == 0.0) {
      return 0.0;
    } else {
      return exp(c * (log(x) - log(loc) - x/loc + 1));
    }
  }

  // Version for a vector argument.
  vector gamma_loc_sigma(vector x, real loc, real c) {
    real log_loc = log(loc);
    int n = num_elements(x);
    vector[n] res;
    for (i in 1:n) {
      if (x[i] == 0.0) {
        res[i] = 0.0;
      } else {
        res[i] = exp(c * (log(x[i]) - log_loc - x[i]/loc + 1));
      }
    }
    return res;
  }

  // Version for per-scan loc and c (one value per observation).
  vector gamma_loc_sigma(vector x, vector loc, vector c) {
    return exp(c .* (log(x) - log(loc) - x ./ loc + 1));
  }

  // Compute c for gamma_loc_sigma() given loc, the location of the mode (peak),
  // and sigma, the standard deviation of the curve.
  real gamma_c(real loc, real sigma) {
    real loc2 = square(loc);
    real sigma2 = square(sigma);
    return 0.5 * (loc2 + loc*sqrt(loc2 + 4*sigma2)) / sigma2;
  }

  // Vectorized version: elementwise gamma_c for per-scan (loc, sigma) pairs.
  vector gamma_c(vector loc, vector sigma) {
    vector[num_elements(loc)] loc2 = square(loc);
    vector[num_elements(sigma)] sigma2 = square(sigma);
    return 0.5 * (loc2 + loc .* sqrt(loc2 + 4*sigma2)) ./ sigma2;
  }
}

//tp:    population only. Each scan slides the population dip by delta_s TRs,
//       via a first-order Taylor (temporal derivative) term.
//width: population -> scan (non-centered)
//beta:  population -> patient (non-centered) -> scan (non-centered)
//noise: two independent per-patient hierarchies, log scale.
//       dip region TR < 30: sigma_p, iid. tail TR >= 30: sigma_out_p with OU, phi sampled.
data {
  int<lower=0> n_obs;
  int<lower=1> n_ppl;
  int<lower=1> n_scans;                                  // total scans across all patients; ragged OK

  array[n_obs] int<lower=1, upper=n_scans> scan;         // obs -> scan
  array[n_scans] int<lower=1, upper=n_ppl> scan_patient; // scan -> patient

  vector[n_obs] y;
  vector<lower=0>[n_obs] x;   // TR index; x == 0 rows dropped in the driver
  vector[n_ppl] gender;       // boy = .5, girl = -.5 (per patient, aligned to patient index)
}

transformed data {
  // obs -> patient, composed from the two maps already passed in.
  array[n_obs] int obs_patient;
  for (i in 1:n_obs) obs_patient[i] = scan_patient[scan[i]];

  // OU tail starts here (inclusive) and runs to the end of the scan
  real ou_lo = 30;

  // Requires rows sorted by scan, then by x within scan.
  array[n_obs] int is_start;      // 1 = first obs of its scan
  array[n_obs] int in_win;        // 1 = inside OU tail
  vector[n_obs] dt;               // gap in TRs from previous obs; 0 at scan starts
  array[n_scans] int n_starts = rep_array(0, n_scans);

  for (i in 1:n_obs) {
    is_start[i] = (i == 1 || scan[i] != scan[i - 1]);
    in_win[i]   = (x[i] >= ou_lo);
    if (is_start[i]) {
      dt[i] = 0;
      n_starts[scan[i]] += 1;
    } else {
      dt[i] = x[i] - x[i - 1];
      if (dt[i] <= 0) reject("x not increasing within scan at obs ", i);
    }
  }

  for (s in 1:n_scans) {
    if (n_starts[s] != 1) reject("scan ", s, " has ", n_starts[s], " blocks; sort rows by scan");
  }

  // 0 = dip region (iid), 1 = tail chain start (marginal), 2 = tail conditional (OU)
  array[n_obs] int cls;
  int n_out = 0;
  int n_wstart = 0;
  int n_wcond = 0;
  for (i in 1:n_obs) {
    if (!in_win[i]) {
      cls[i] = 0;
    } else if (is_start[i]) {
      cls[i] = 1;
    } else if (!in_win[i - 1]) {
      cls[i] = 1;
    } else {
      cls[i] = 2;
    }
    if (cls[i] == 0) n_out += 1;
    if (cls[i] == 1) n_wstart += 1;
    if (cls[i] == 2) n_wcond += 1;
  }

  array[n_out] int idx_out;
  array[n_wstart] int idx_wstart;
  array[n_wcond] int idx_wcond;
  array[n_wcond] int idx_wprev;
  vector[n_wcond] dt_wcond;
  {
    int a = 1;
    int b = 1;
    int c = 1;
    for (i in 1:n_obs) {
      if (cls[i] == 0) {
        idx_out[a] = i;
        a += 1;
      } else if (cls[i] == 1) {
        idx_wstart[b] = i;
        b += 1;
      } else {
        idx_wcond[c] = i;
        idx_wprev[c] = i - 1;
        dt_wcond[c]  = dt[i];
        c += 1;
      }
    }
  }
  array[n_out] int pat_out = obs_patient[idx_out];
}

parameters {
  //timing. Population peak on log scale; scans slide around it.
  real mu_tp_log;
  real<lower=0> sigma_delta;        // scan-to-scan slide spread, TRs
  vector[n_scans] z_delta;          // scan level, non-centered

  //width -> SD of the curve in TRs, log scale. Population -> scan directly.
  real mu_width_log;
  real<lower=0> sigma_width_scan;   // scan-to-scan
  vector[n_scans] z_width;          // scan level, non-centered

  //amplitude, log scale.
  real mu_beta_log;
  real beta_gender;                 // boy vs girl depth on log scale (0 = no difference)
  real<lower=0> sigma_beta;         // between patients
  vector[n_ppl] z_beta_p;           // patient level, non-centered
  real<lower=0> sigma_beta_scan;    // within patient
  vector[n_scans] z_beta;           // scan level, non-centered

  //per-patient noise in the dip region (iid), log scale.
  real mu_log_sigma;
  real<lower=0> sigma_log_sigma;
  vector[n_ppl] z_sigma;

  //per-patient noise in the tail (OU marginal SD), log scale. Independent of dip region.
  real mu_log_sigma_out;
  real<lower=0> sigma_log_sigma_out;
  vector[n_ppl] z_sigma_out;

  real<lower=0, upper=1> phi;       // OU per-TR correlation in the tail
}

transformed parameters {
  real<lower=0> tp_pop = exp(mu_tp_log);                // shared peak time, TRs
  vector[n_scans] delta_s = sigma_delta * z_delta;      // per-scan slide, TRs (+ = later)

  vector[n_ppl] beta_log = mu_beta_log + beta_gender * gender + sigma_beta * z_beta_p;

  vector[n_scans] beta_log_s = beta_log[scan_patient] + sigma_beta_scan * z_beta;
  vector[n_scans] beta_s     = exp(beta_log_s);

  vector[n_scans] width_log_s = mu_width_log + sigma_width_scan * z_width;
  vector<lower=0>[n_scans] width_dip_s = exp(width_log_s);

  vector[n_scans] c_dip_s = gamma_c(rep_vector(tp_pop, n_scans), width_dip_s);

  vector<lower=0>[n_ppl] sigma_p     = exp(mu_log_sigma + sigma_log_sigma * z_sigma);
  vector<lower=0>[n_ppl] sigma_out_p = exp(mu_log_sigma_out + sigma_log_sigma_out * z_sigma_out);
}

model {
  //tp priors. exp(2.4) ~ 11 TR.
  mu_tp_log     ~ normal(2.4, 0.3);      //says that population median tp is around 11 TRs, roughly 8-15
  sigma_delta   ~ normal(0, 5);          //half-normal, weak: scans can slide a few TRs, data decides how many
  z_delta       ~ std_normal();          //normalized prior here (see transformed parameters for implementation)

  //width priors. exp(1.6) ~ 5 TR.
  mu_width_log      ~ normal(1.6, 0.3); //says width of the gamma is ~5 trs
  sigma_width_scan  ~ normal(0, 0.3);
  z_width           ~ std_normal();  //normalized prior here (see transformed parameters for implementation)

  //beta priors. exp(0.55) ~ 1.7 BOLD units.
  mu_beta_log     ~ normal(0.55, 0.28); //says the typical dip is around 1.7
  beta_gender     ~ normal(0, 0.2);  //centered on no effect
  sigma_beta      ~ normal(0, 0.2);  //says that patients don't vary much in amplitude
  z_beta_p        ~ std_normal();   //normalized prior here (see transformed parameters for implementation)
  sigma_beta_scan ~ normal(0, 0.3);  //says that scans from the same patient don't vary much in amplitude but slightly more than patient level
  z_beta          ~ std_normal();   //normalized prior here (see transformed parameters for implementation)

  //dip region noise priors. exp(0.6) ~ 1.8.
  mu_log_sigma     ~ normal(0.6, 0.5);
  sigma_log_sigma  ~ normal(0, 0.5);
  z_sigma          ~ std_normal();

  //tail noise priors. exp(1.0) ~ 2.7, believed bigger than dip region.
  mu_log_sigma_out     ~ normal(1.0, 0.5);
  sigma_log_sigma_out  ~ normal(0, 0.5);
  z_sigma_out          ~ std_normal();

  phi ~ beta(2, 2);   //says that phi could be anything between 0 and 1, just not right at the edges

  //population dip for each obs, using its scan's width
  vector[n_obs] c_obs = c_dip_s[scan];
  vector[n_obs] f = gamma_loc_sigma(x, rep_vector(tp_pop, n_obs), c_obs);
  //slide helper: how the curve changes when slid 1 TR later (minus its time slope)
  vector[n_obs] g = f .* c_obs .* (1 / tp_pop - inv(x));

  vector[n_obs] mu = -beta_s[scan] .* (f + delta_s[scan] .* g); //dip slid by delta_s; the - sign makes it a dip
  vector[n_obs] e  = y - mu;   //the residual of where y is vs where the dip is
  vector[n_obs] s_tail = sigma_out_p[obs_patient];  //tail noise for each observation based on the patient it corresponds to

  //phi is sampled, so the OU weights are computed here
  real log_phi = log(phi);
  vector[n_wcond] rho      = exp(dt_wcond * log_phi);              // phi^dt
  vector[n_wcond] innov_sf = sqrt(-expm1(2 * dt_wcond * log_phi)); // sqrt(1 - phi^(2dt))

  //iid in dip region
  target += normal_lpdf(e[idx_out] | 0, sigma_p[pat_out]); //each residual independent

  //OU in tail; chain restarts at each scan and on re-entry
  target += normal_lpdf(e[idx_wstart] | 0, s_tail[idx_wstart]); //says that residual at start of the tail is normal around 0
  target += normal_lpdf(e[idx_wcond] | rho .* e[idx_wprev], s_tail[idx_wcond] .* innov_sf);
  //all residuals in the tail are normal around the last residual times the correlation
  //sd is patient noise * innov_sf, which shrinks the noise based on the time gap since the point before it
}

generated quantities {
  // boy-girl difference in dip depth, BOLD units. Positive = boys dip deeper.
  real mem_gender = exp(mu_beta_log + 0.5*beta_gender)
                  - exp(mu_beta_log - 0.5*beta_gender);

  vector[n_scans] tp_dip_s = tp_pop + delta_s;     // approx per-scan dip time, TRs

  real sigma_median     = exp(mu_log_sigma);       // MEDIAN patient noise SD, dip region
  real sigma_out_median = exp(mu_log_sigma_out);   // MEDIAN patient noise SD, tail
  real width_median     = exp(mu_width_log);       // population median width, TRs
  real tp_median        = exp(mu_tp_log);          // population timing, TRs
}