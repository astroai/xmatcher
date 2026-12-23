# Crossmatch algorithms & mathematical foundations

The candidate search, matchers, scores and epoch handling implemented in `xmatcher`, with the formulas the code evaluates.

---

## 1. Introduction & architecture

### The astronomical challenge

Crossmatching catalogues differs from a relational `JOIN`:

- **Spherical geometry**: sources lie on the celestial sphere, where planar coordinate arithmetic fails near the poles and across RA = 0/360.
- **Astrometric uncertainties**: errors range from sub-milliarcsecond (Gaia) to arcseconds (ground-based seeing, radio, X-ray).
- **Proper motion**: decade-long baselines between surveys move stars by arcseconds.
- **Different resolutions and bandpasses**: an optical source (0.5″ PSF) may correspond to a radio component (5″ beam) or a blended WISE centroid (6″).
- **Crowded fields**: in dense regions (Galactic bulge, globular clusters, Magellanic Clouds) chance alignments become likely.

### Processing pipeline

```mermaid
flowchart TD
    IN["Catalogues<br/>RA, Dec, errors, motion, photometry"] --> EP["Optional epoch alignment<br/>(target_epoch, torchsky)"]
    EP --> CS["Candidate search<br/>torchsky declination-zone index (exact)"]
    CS --> M{"Matcher"}
    M -->|"angular-separation"| S1["θ ≤ R"]
    M -->|"scaled-positional-errors"| S2["θ ≤ min(R, N·(σ₁+σ₂))"]
    M -->|"error-ellipse"| S3["Mahalanobis d² ≤ N²"]
    M -->|"likelihood-ratio"| S4["Sutherland & Saunders LR<br/>(torchsky associate / associate_many)"]
    M -->|"ml / xgb / auf / macauff"| S5["Score candidates"]
    S1 --> OUT["matches = best | all | unique | mutual, keep_rows<br/>optional p_match, post_match_filter"]
    S2 --> OUT
    S3 --> OUT
    S4 --> OUT
    S5 --> OUT
```

Publishing evaluated pairs as content-addressed records is a separate step ([section 9](#9-provenance-identity-deterministic-association-xmatchassociationv1)).

---

## 2. Algorithm capabilities & selection guide

| Matcher | Required inputs | Criterion or score | Output columns | Typical use |
|---|---|---|---|---|
| `match_method="angular-separation"` | RA, Dec | Great-circle separation $\theta \le R$ | `sep_arcsec` | Uniform search radius. |
| `match_method="scaled-positional-errors"` | RA/Dec errors or `default_pos_error_arcsec` | $\theta \le \min(R, N_\sigma(\sigma_1+\sigma_2))$ | `sep_arcsec` | Positional errors that vary row to row. |
| `match_method="error-ellipse"` | Errors plus correlation, or 5-parameter covariance | Mahalanobis $d_{\text{M}}^2 \le N_\sigma^2$ | `sep_arcsec` | Anisotropic or correlated errors. |
| `match_method="likelihood-ratio"`, two catalogues | `lr_magnitude_column`; errors (or `default_pos_error_arcsec`) on both sides | Likelihood ratio and reliability | `log_lr`, `reliability` | Low-resolution (radio, X-ray) against dense optical/IR catalogues. |
| `match_method="likelihood-ratio"` with $\ge 3$ catalogues, `nway_match()` | Errors in every catalogue; magnitudes (required for `match_method="likelihood-ratio"`) | $N$-way hypothesis posterior | `reliability` or `p_match`, `log_lr`, `p_any`, `nway_best`, `sep_arcsec_<k>` | Simultaneous multi-survey association. |
| `probabilistic=True` or `prior_columns` | Errors on both sides | Pairwise Bayesian posterior | `p_match` | Extra score on the final pairs of any pairwise matcher. |
| `match_method="ml"` | `ml_color_columns` | Random-forest score | `ml_score` | Ranking with colour features. |
| `match_method="xgb"` | `ml_color_columns` | Gradient-boosted-tree score | `xgb_score` | As `ml`, with boosted trees. |
| `match_method="auf"` | RA, Dec | Background-subtracted separation histogram | `auf_prob` | Empirical radial offset model. |
| `match_method="macauff"` | RA, Dec; optional `macauff_magnitude_columns` | `auf` log-odds plus magnitude-difference log likelihood ratios | `macauff_prob` | `auf` with photometric re-weighting. |
| `epoch_candidates()` | RA, Dec and an epoch or epoch window per row (Julian years, JD or MJD: `epoch_unit`); a HATS reference with proper motions; rows without a finite position get no candidates | Closest approach over the window $\le R$ | `sep_arcsec`, `sep_max_arcsec`, `epoch_closest`, `rank` | Survey or literature rows against Gaia, each at its own epoch. |
| `fof_match()` | RA, Dec, $\ge 2$ catalogues | Connected components of the match graph | `bundle_id`, `n_cats`, `_src_cats` | Grouping blends or multi-catalogue bundles. |

$R$ is `radius_arcsec` and $N_\sigma$ is `max_normalized_offset` (default 3). `match_method="likelihood-ratio"` (two catalogues) requires `lr_magnitude_column`; `scaled-positional-errors` and `error-ellipse` need error metadata, or `default_pos_error_arcsec`, on both sides.

---

## 3. Candidate search

The engines and their limits are listed in the [API reference](api.md#execution-engines). The `fast` engine, the Ray tasks of `engine="ray"`, `ray-union` and `ray-anchor` all use torchsky's declination-zone index (`SkyIndex`); `astropy` uses `match_to_catalog_sky` for `angular-separation` with `matches="best"` and `search_around_sky` otherwise.

### Declination-zone index

`SkyIndex.build` sorts the right catalogue once by (zone, right ascension), where zones are declination bands of height $h$. A left row with window radius $W$ scans the zones that meet $[\delta - W, \delta + W]$ and, in each, one right-ascension interval of half-width $\arcsin(\sin W / \cos\delta)$; a window that reaches a pole scans the full circle, and an interval crossing RA 0/360 is split. The candidate set is always a superset of the true pairs, whatever $h$ is; $h$ changes only the cost, $O((N + M)\log M + K)$ for $K$ candidates, which are processed in bounded batches.

Each candidate passes a padded chord prefilter, $\|\mathbf{r}_1 - \mathbf{r}_2\|^2 \le 4\sin^2(W/2)$ (see the chord relation below), and is accepted on its exact great-circle separation (atan2 form, float64). torchsky returns these exact separations; `xmatcher` reports them in arcseconds as `sep_arcsec`. Every engine applies the same matcher filters and tie-breaks, so `matches="best"` keeps the lowest right-row index among equally good counterparts.

### Search radius per matcher

The radius passed to the search depends on the matcher:

- `angular-separation`, `likelihood-ratio`, `ml`, `xgb`, `auf`, `macauff`: $R$.
- `scaled-positional-errors`: $\min\left(R,\; N_\sigma(\max_i \sigma_{1,i} + \max_j \sigma_{2,j})\right)$, followed by the per-pair test in [section 4B](#b-sigma-adaptive-matching-match_methodscaled-positional-errors).
- `error-ellipse`: the covariance bound of [section 4C](#c-sky-ellipse--mahalanobis-distance-match_methoderror-ellipse), capped at $R$.

For `match_method="likelihood-ratio"` torchsky's `associate` runs its own gated search and no engine search runs; `engine="astropy"`, `"ray"` or `"stilts"` is an error.

### Unit-vector chord search

The zone index's prefilter, and the radius counts of the `ml`/`xgb` density feature and `diagnostics`, compare chords of 3-D unit vectors:

$$
\mathbf{r} = (\cos\delta\cos\alpha,\; \cos\delta\sin\alpha,\; \sin\delta)
$$

A chord $d = \|\mathbf{r}_1 - \mathbf{r}_2\|$ and the great-circle angle $\theta$ satisfy

$$
d = 2\sin\left(\frac{\theta}{2}\right), \qquad \theta = 2\arcsin\left(\frac{d}{2}\right).
$$

The search chord is $2\sin(\theta_{\text{radius}}/2)$, with $\theta_{\text{radius}}$ capped at $180^\circ$, so the chord ball contains exactly the points within the angular radius.

### Multi-dimensional ranking (`extra_distance_columns`)

With `matches="best"` and `extra_distance_columns={"phot_g_mean_mag": 0.5}`, the `fast` and `ray` engines collect every candidate that passes the matcher's spatial test and keep, per primary row, the one with the smallest

$$
D^2 = \|\mathbf{r}_1 - \mathbf{r}_2\|^2 + \sum_k \left(w_k\,\frac{c_{1,k} - c_{2,k}}{s_k}\right)^2
$$

where $w_k$ is the column weight and $s_k$ the population standard deviation of column $k$ over both catalogues combined (1 when it is zero). The spatial term is the squared chord in radians, which is negligible next to any non-zero photometric term at arcsecond scales: within the radius, the choice is effectively photometric. `extra_distance_columns` applies to the geometric matchers (`angular-separation`, `scaled-positional-errors`, `error-ellipse`); the scoring matchers rank by their own score and reject it.

### One-to-one matching (`matches="unique"`, `matches="mutual"`)

`matches="best"` reduces each primary row independently, so one secondary source
can be the best counterpart of several primaries. `matches="unique"` instead
assigns the admitted pairs one-to-one. Every engine and scoring matcher runs
as for `matches="all"`; the pairs are then taken in order of the rank `matches="best"`
uses (separation for `angular-separation`, $\theta/\min(R, N_\sigma(\sigma_1+\sigma_2))$ for
`scaled-positional-errors`, $d_{\text{M}}^2$ for `error-ellipse`, $D$ for `extra_distance_columns`, the
score, descending, for `likelihood-ratio`, `ml`, `xgb`, `auf` and `macauff`), with ties
broken by separation, then the lower secondary row, then the lower primary
row. A pair is kept when neither of its rows is already taken, so a primary
whose best counterpart went to a better pair takes its best free one; the
result does not depend on the engine (with `engine="stilts"`, STILTS supplies
the admitted pairs and xmatcher assigns them).

`matches="mutual"` keeps only the pairs that are the best of both their rows,
under the same ranks and tie-breaks: the first round below. This is STILTS
`tmatch2 find=best` (TOPCAT's symmetric best match). A row whose best
counterpart prefers another row stays unmatched, so `matches="mutual"` is a subset
of `matches="unique"`, equal to it when no row has to fall back to a second-best
counterpart.

The greedy pass is computed in rounds: every pair that is the best remaining
pair of both its rows is kept, and the pairs that share a row with a kept pair
are removed. Under a strict order this gives exactly the greedy result, so the
rounds can be vectorised. The partitioned native HATS path (serial or on Ray)
gathers every pixel's admitted pairs and reduces them once, over all pixels, so
a counterpart near a pixel boundary is never given to primaries in two pixels.
`post_match_filter` applies after the selection, and a rejected pair is not
replaced. Neither mode is available for the $N$-way association, `ray-union`,
`ray-anchor` or the bounded-memory path; both are rejected there.

---

## 4. Astrometric & distance matchers

### A. Simple positional matching (`match_method="angular-separation"`)

A pair $(i, j)$ is a candidate when $\theta(i, j) \le R$. `matches="best"` keeps $j^* = \arg\min_j \theta(i, j)$; `matches="all"` keeps every candidate.

Worked examples for every matcher in this section, with the per-side error columns they need, are in the [user guide cookbook](usage.md#4-crossmatch-algorithm-cookbook).

---

### B. Sigma-adaptive matching (`match_method="scaled-positional-errors"`)

The admission radius scales with the positional errors of each pair. Each row's radial error is

$$
\sigma = \sqrt{\sigma_{\alpha*}^2 + \sigma_\delta^2}
$$

The RA error column is used as given, as the tangent-plane (east) error $\sigma_{\alpha*}$; it is not multiplied by $\cos\delta$. Errors are converted with the catalogue's `pos_err_units`. Other sources of $\sigma$:

- `default_pos_error_arcsec` $= \sigma_0$ is a per-axis floor: $\sigma \leftarrow \max(\sigma, \sqrt{2}\,\sigma_0)$, or $\sqrt{2}\,\sigma_0$ alone when the catalogue has no error columns.
- With only 5-parameter covariance columns, $\sigma = \sqrt{C_{\alpha*\alpha*} + C_{\delta\delta}}$.
- At a target epoch, $\sigma = \sqrt{\operatorname{tr} \mathbf{C}_{\text{pos}}(t)}$ from the propagated covariance ([section 5A](#a-epoch-propagation-target_epoch)).
- A drift prior ([section 5B](#b-assumed-kinematic-drift-prior-pm_priortrue-wilson-2023)) is added in quadrature.

A pair is admitted when

$$
\theta \le \min\left(R,\; N_\sigma(\sigma_1 + \sigma_2)\right)
$$

The two errors add linearly, not in quadrature. Rows with a non-finite limit are rejected. For `matches="best"` candidates are ranked by

$$
\text{rank} = \frac{\theta}{\min\left(R,\; N_\sigma(\sigma_1 + \sigma_2)\right)}
$$

which is $\theta / (N_\sigma(\sigma_1+\sigma_2))$ whenever the radius cap is inactive. The rank is used internally and is not written to the output.

> [!CAUTION]
> `radius_arcsec` is a hard ceiling. Some catalogues contain corrupt errors (Pan-STARRS1 DR1 has rows with `e_RAJ2000` of hundreds of arcseconds); the ceiling keeps such rows from accepting counterparts outside the requested radius.

---

### C. Sky ellipse & Mahalanobis distance (`match_method="error-ellipse"`)

The full $2\times 2$ positional covariance of each row is used.

#### Covariance of each row

In arcsec², on the row's own (east, north) axes:

$$
\mathbf{C}_i = \begin{pmatrix} \sigma_{\alpha*,i}^2 & \rho_i\sigma_{\alpha*,i}\sigma_{\delta,i} \\ \rho_i\sigma_{\alpha*,i}\sigma_{\delta,i} & \sigma_{\delta,i}^2 \end{pmatrix}
$$

taken from, in order of preference: RA/Dec error columns with the optional `corr_column` ($\rho = 0$ without it); the positional block of the 5-parameter `astrometric_covariance_columns`; or the isotropic floor $\sigma_0^2$. The floor also bounds each diagonal term from below, a propagated target-epoch covariance replaces the reference-epoch one where it is valid, and a drift prior adds $\sigma_{\text{drift}}^2/2$ to each diagonal term.

#### Pair offset and joint covariance

The offset is resolved on the tangent plane at the pair's midpoint $\hat{\mathbf{m}} = (\mathbf{r}_1 + \mathbf{r}_2)/\|\mathbf{r}_1 + \mathbf{r}_2\|$, with east and north axes $(\hat{\mathbf{e}}_m, \hat{\mathbf{n}}_m)$, and scaled so that its length is the exact arc:

$$
\Delta\mathbf{r} = \frac{\theta}{\|\mathbf{r}_1 - \mathbf{r}_2\|}\begin{pmatrix} (\mathbf{r}_1 - \mathbf{r}_2)\cdot\hat{\mathbf{e}}_m \\ (\mathbf{r}_1 - \mathbf{r}_2)\cdot\hat{\mathbf{n}}_m \end{pmatrix}
$$

Each covariance is rotated from its row's axes to the midpoint axes, $\mathbf{C}_i' = \mathbf{M}_i \mathbf{C}_i \mathbf{M}_i^T$, where $\mathbf{M}_i$ holds the projections of $(\hat{\mathbf{e}}_m, \hat{\mathbf{n}}_m)$ on the row's own east and north vectors. This stays correct near the poles, where $\Delta\alpha\cos\bar\delta$ does not. The joint covariance is

$$
\mathbf{C} = \mathbf{C}_1' + \mathbf{C}_2' = \begin{pmatrix} C_{11} & C_{12} \\ C_{12} & C_{22} \end{pmatrix}
$$

and

$$
d_{\text{M}}^2 = \Delta\mathbf{r}^T\mathbf{C}^{-1}\Delta\mathbf{r} = \frac{C_{22}\Delta x^2 - 2C_{12}\Delta x\Delta y + C_{11}\Delta y^2}{C_{11}C_{22} - C_{12}^2}
$$

A pair is admitted when $d_{\text{M}}^2 \le N_\sigma^2$ and $\theta \le R$. Pairs with a singular joint covariance (determinant $\le 10^{-30}$ arcsec⁴) are rejected. `matches="best"` keeps the smallest $d_{\text{M}}^2$.

#### Search radius

With $A = \max\sigma_{\alpha*,1}^2 + \max\sigma_{\alpha*,2}^2$ and $D = \max\sigma_{\delta,1}^2 + \max\sigma_{\delta,2}^2$ over all rows, the candidate radius is

$$
\min\left(R,\; N_\sigma\sqrt{A + D + \sqrt{AD}}\right)
$$

which bounds the largest eigenvalue of any joint covariance, so no admissible pair is missed.

---

## 5. Kinematics & proper motion propagation

### A. Epoch propagation (`target_epoch`)

All epoch propagation calls torchsky (`torchsky.wcs`); coordinates must be ICRS.

- **Angular motion** (`propagate_proper_motion`): proper motions $(\mu_{\alpha*}, \mu_\delta)$ in mas/yr, with $\mu_{\alpha*}$ already including $\cos\delta$, are applied by unit-distance Cartesian propagation, as astropy's `SkyCoord.apply_space_motion` does without distance and radial velocity. To first order in $\Delta t = t - t_0$ (years), $\Delta\alpha\cos\delta \approx \mu_{\alpha*}\Delta t$ and $\Delta\delta \approx \mu_\delta\Delta t$; the propagation itself stays exact at the poles.
- **Space motion** (`propagate_space_motion`): used for rows with finite parallax $> 0$ and radial velocity when the catalogue declares both columns and the implied speed is below $c/2$; other rows take the angular path.
- **Covariance** (`error-ellipse` and `scaled-positional-errors`): the five-parameter covariance $\mathbf{C}_5$ of $(\alpha*, \delta, \mu_{\alpha*}, \mu_\delta, \varpi)$ is transported with the Jacobian $\mathbf{J}$ of the propagated position,

$$
\mathbf{C}_{\text{pos}}(t) = \mathbf{J}\,\mathbf{C}_5\,\mathbf{J}^T
$$

  using the first four parameters on the angular path. Target-epoch `scaled-positional-errors` requires this covariance; missing motion on rows away from the target epoch is an error.

Epochs are Julian years $J$; an `epoch_column` in Julian Dates or Modified Julian Dates (`epoch_unit="jd"` or `"mjd"`) is converted with $J = 2000 + (\mathrm{JD} - 2451545)/365.25$ and $\mathrm{JD} = \mathrm{MJD} + 2400000.5$.

Every path moves positions with one function, `xmatcher.alignment.align_to_epoch`: the in-memory engines, the bounded-memory path, HATS-native pixel tasks, `fof_match`, the $N$-way association, `ray-union` and `ray-anchor`, so they agree row for row. Its rules:

- A row moves when it has a finite proper motion and an epoch: its own (`epoch_column`) or, when that is null, the catalogue `epoch` (an information line counts these rows).
- A catalogue that declares neither an epoch nor proper motions is taken to be at the target epoch (except for `scaled-positional-errors`, whose uncertainty needs a date).
- Any other row away from the target epoch that cannot move (no finite motion, a dated catalogue without motion columns, or no epoch at all) keeps its catalogue position: a warning that counts the rows, or an error with `require_motion` and for target-epoch `scaled-positional-errors`. `pm_prior` instead gives the dated ones the drift prior of §B (logged at information level).
- A catalogue without proper-motion columns is at the target epoch when its nominal `epoch` is, even if an `epoch_column` dates each row (2MASS from the registry, at J2000.0); `pm_prior` measures each row's drift from its own date.
- Epochs that are not plausible Julian years (1000–3000) are an error.

`ray-anchor` moves only the catalogues that declare motion; it flags the others' rows with `pm_warn` instead of reporting them.

---

### B. Assumed kinematic drift prior (`pm_prior=True`, Wilson 2023)

Faint stars often lack measured proper motions. With `pm_prior=True` and a `target_epoch`, catalogues that declare an epoch but no proper-motion columns, and the rows of a catalogue with proper-motion columns whose motion is missing, receive an assumed drift uncertainty, following the approach of Wilson (2023). Rows with a measured motion get none. The coefficients below are `xmatcher`'s own assumed model; they have not been checked against that paper.

The assumed proper-motion dispersion at Galactic latitude $b$ (computed from the J2000 Galactic pole), as the RMS of the total motion (both axes together, so $\sigma_\mu/\sqrt{2}$ per axis), is

$$
\sigma_\mu(b) = 3 + 7\exp\left(-\frac{|b|}{20^\circ}\right) \quad [\text{mas/yr}]
$$

With `pm_prior_magnitude_column`, it is multiplied by a distance proxy (missing magnitudes count as 15):

$$
S(m) = \operatorname{clip}\left(10^{-0.2(m - 15)},\; 0.3,\; 3.0\right)
$$

The drift over the baseline is

$$
\sigma_{\text{drift}} = \sigma_\mu(b)\,S(m)\,\frac{|\Delta t|}{1000} \quad [\text{arcsec}]
$$

It is added in quadrature to the radial error used by `scaled-positional-errors`, `likelihood-ratio`, `ml`, `xgb`, `auf` and `p_match`, and as $\sigma_{\text{drift}}^2/2$ to each tangent-plane variance for `error-ellipse` and the $N$-way association. The bounded-memory (spill) path and HATS-native pixel tasks apply the prior as the in-memory engines do (the drift widens errors; positions do not move).

---

### C. Pairwise epochs and annual parallax (`pairwise_epochs=True`)

A single-epoch survey observed each row $j$ at its own epoch $t_j$. With `pairwise_epochs`, the catalogue with proper motions and barycentric positions (the *moving* catalogue, left when both qualify) is compared with each row $j$ of the other (*fixed*) catalogue at $t_j$:

$$
\theta_{ij} = \angle\bigl(\hat{\mathbf u}_i(t_j),\ \hat{\mathbf v}_j\bigr),
\qquad \theta_{ij} \le R
$$

where $\hat{\mathbf u}_i(t)$ is row $i$ propagated to $t$ as in [A](#a-epoch-propagation-target_epoch) (6D when complete) and $\hat{\mathbf v}_j$ is the fixed row's catalogue position. A fixed row without an epoch takes the catalogue's nominal `epoch` (an error when there is none), and epochs outside 1000–3000 as Julian years are rejected as a wrong `epoch_unit` or as placeholders.

**Annual parallax.** A fixed catalogue with `observer="earth"` gives positions seen from the Earth on the night of observation, which carry each star's annual parallax. The moving star's barycentric direction $\hat{\mathbf u}$ is then replaced by the direction from the Earth,

$$
\hat{\mathbf u}' = \frac{\hat{\mathbf u} - \varpi\,\mathbf E(t_j)}{\lVert \hat{\mathbf u} - \varpi\,\mathbf E(t_j) \rVert}
$$

with $\varpi$ the parallax in radians and $\mathbf E$ the Earth's barycentric position in au (ERFA `epv00`). Rows without a positive parallax are not shifted. Aberration and light deflection are left out: the survey's astrometric calibration against a reference catalogue removes them.

**Candidate search.** Row $i$ is first moved to the middle $t_0$ of the fixed epochs' range $[t_a, t_b]$. Over that range it can move at most

$$
s_i = 1.01\,\max\bigl(\theta(\hat{\mathbf u}_i(t_0), \hat{\mathbf u}_i(t_a)),\ \theta(\hat{\mathbf u}_i(t_0), \hat{\mathbf u}_i(t_b))\bigr) + 1.05\,\varpi_i + 0.1\ \text{mas}
$$

(the parallax term only for an Earth observer; the factors cover perspective curvature and the Earth's distance from the barycentre, at most 1.03 au). Rows are grouped by $s_i$ in powers of two from $\max(R/4, 1\ \text{mas})$, and each group is searched once with radius $R + s$ for its largest $s$, so slow rows keep a tight search. Every candidate is then tested exactly at its fixed row's epoch. `matches="best"` keeps the smallest $\theta_{ij}$ per left row (ties: smaller right index); `"unique"` and `"mutual"` reduce the admitted pairs as in [section 3](#one-to-one-matching-matchesunique-matchesmutual).

---

### D. Epoch windows against a HATS reference (`epoch_candidates`)

A measurement $i$ (a survey spectrum, a literature star) has a position $\hat{\mathbf q}_i$ taken at one epoch, or at an unknown time within $[t_{0,i}, t_{1,i}]$ (an unknown epoch is a window, for example 1990–2025). The reference is a HATS catalogue of positions $\hat{\mathbf p}_j$ at one epoch $T$ with proper motions, moved as in [A](#a-epoch-propagation-target_epoch) on the angular path:

$$
\hat{\mathbf u}_j(t) = \frac{\hat{\mathbf p}_j + t\,\mathbf v_j}{\lVert \hat{\mathbf p}_j + t\,\mathbf v_j \rVert},
\qquad t \text{ in years from } T
$$

with $\mathbf v_j \perp \hat{\mathbf p}_j$ the proper motion as a tangent vector. A source whose motion is missing (either component null or NaN) has $\mathbf v_j = 0$ and stays at $\hat{\mathbf p}_j$; the rows read without one are counted and logged once as a warning. Source $j$ is a candidate of $i$ when it comes within $R_i$ during the window: $\min_{t \in [t_0, t_1]} \theta(\hat{\mathbf u}_j(t), \hat{\mathbf q}_i) \le R_i$.

**Closest approach.** With $a = \hat{\mathbf p}\cdot\hat{\mathbf q}$, $b = \mathbf v\cdot\hat{\mathbf q}$ and $e = \mathbf v\cdot\mathbf v$,

$$
\hat{\mathbf u}(t)\cdot\hat{\mathbf q} = \frac{a + t\,b}{\sqrt{1 + t^2 e}}
$$

has one stationary point, at $t^* = b/(a e)$: a maximum (the closest approach) when $a > 0$, a minimum (the largest separation) when $a < 0$, that is when the source is more than 90° from the measurement. One extreme over the window is therefore at $t^*$ when it falls inside the window, and the other at one of its ends. Both are returned, as `sep_arcsec` and `sep_max_arcsec`, with the time of the closest approach (`epoch_closest`). For a known epoch ($t_0 = t_1$) they are the separation at that epoch. `sep_max_arcsec` $\le R$ means the source is within the radius at every epoch of the window, so the match does not depend on when the measurement was taken.

**Search.** Over the window the source is never further than $\mu_j \Delta t_i$ from $\hat{\mathbf p}_j$, where $\Delta t_i = \max(|t_{0,i} - T|, |t_{1,i} - T|)$, since $\tan\theta(\hat{\mathbf u}_j(t), \hat{\mathbf p}_j) = \lVert t\,\mathbf v_j\rVert$. Given a bound $\mu_{\max}$ on the proper motions, a partition of radius $\rho$ about its centre $\hat{\mathbf c}$ can hold a candidate of $i$ only when

$$
\theta(\hat{\mathbf c}, \hat{\mathbf q}_i) \le \rho + R_i + \mu_{\max}\,\Delta t_i ,
$$

so only those partitions are read, each once, with only the requested columns. In a partition, the sources are grouped by their reach $\mu_j \Delta t$ ($\Delta t$ the partition's largest $\Delta t_i$) in powers of two from 1 arcsec, and each group is searched with the torchsky zone index within $R_i$ plus its largest reach; the closest approach then decides. A source's own motion sets its search, so slow stars keep a tight one, a fast star is found however far it moved, and a few fast stars do not widen the search of a dense partition. Every reference row is in one partition, so no margin cache is needed and no pair is found twice. A partition with a source faster than $\mu_{\max}$ is an error; the bound must also hold for partitions that are not read.

The result has one row per candidate, ranked by `sep_arcsec` within each measurement. Adoption (nearest, unique, a likelihood) is the caller's choice.

---

## 6. Probabilistic & Bayesian matchers

### A. Sutherland & Saunders (1992) likelihood ratio (`match_method="likelihood-ratio"`)

The two-catalogue LR matcher calls torchsky's `associate` with the primary as the left catalogue. It suits cross-identification of a low-resolution catalogue against a dense optical/IR one, where a candidate's magnitude carries information beyond its offset.

```mermaid
flowchart LR
    A["Offset Δ"] --> B["2-D Gaussian density<br/>f(Δ)"]
    C["Candidate magnitude m"] --> D["Counterpart distribution<br/>q(m), learnt by EM"]
    E["Secondary catalogue"] --> F["Background density<br/>n(m)"]
    B --> G["LR = q(m)·f(Δ) / n(m)"]
    D --> G
    F --> G
    G --> H["Reliability<br/>π·LR_j / ((1-π) + π·Σ LR_k)"]
```

#### Likelihood ratio

$$
LR_{ij} = \frac{q(m_j)\,f(\Delta_{ij})}{n(m_j)}
$$

**Positional density $f$**: the surface density (per arcsec²) of an isotropic 2-D Gaussian,

$$
f(\Delta) = \frac{1}{2\pi\sigma^2}\exp\left(-\frac{\Delta^2}{2\sigma^2}\right), \qquad \sigma^2 = \frac{\sigma_1^2 + \sigma_2^2}{2}
$$

where $\sigma_1, \sigma_2$ are the radial errors of [section 4B](#b-sigma-adaptive-matching-match_methodscaled-positional-errors) (both catalogues need errors or `default_pos_error_arcsec`), so $\sigma^2$ is the combined per-axis variance. $f$ peaks at zero offset. The Rayleigh density $2\pi\Delta f(\Delta)$ is the density of the offset length, not a surface density, and would make $LR$ vanish for a coincident counterpart.

**Background $n(m)$**: the surface density $\nu$ of the secondary sources that are nobody's counterpart, times the magnitude distribution of all the secondary's sources, $n(m) = \nu\,b(m)$. $\nu$ is one number for the catalogue, fitted with the match by maximum likelihood, over the secondary's footprint: the HEALPix order-10 cells (3.4 arcmin) that hold one of its sources, or a primary with one of them within $R$. Give `likelihood-ratio` the secondary's whole field: a cell counts in full, so $\nu$ is too low for a catalogue cut out around the primaries. A sparse secondary, with fewer than about three sources per cell (1000 per square degree), leaves cells of its field empty: with $\lambda$ sources per cell on average, $\nu$ is too high by $1/(1 - e^{-\lambda})$ and $LR$ too low by the same factor. The fitted $Q$ is then the fraction of the primaries in the footprint, too high by about that factor, and the reliability stays right; with a given `lr_counterpart_fraction` the reliability is too low.

**Counterpart distribution $q(m)$**: learnt by EM from the match posteriors. $b$ and $q$ are histograms of the secondary's `lr_magnitude_column` with $\min(50, \lfloor\sqrt{n}\rfloor)$ bins spanning its finite values. With fewer than 10 finite magnitudes the LR is positional only (a warning is logged). With `lr_primary_magnitude_column`, the feature is the colour $m_2 - m_1$ (secondary magnitude minus that primary column), and both distributions are learnt from the candidate pairs.

#### Gate and reliability

Candidates pass a $\chi^2_2$ gate, $d_{\text{M}}^2 \le k^2$ with $k^2$ the $1 - 10^{-4}$ quantile, and $\theta \le R$. The reliability of candidate $j$ of primary $i$ is the posterior

$$
R_{ij} = \frac{\pi\,LR_{ij}}{(1 - \pi) + \pi\sum_k LR_{ik}}, \qquad \pi = Q\,(1 - 10^{-4})
$$

where $Q$ is the prior probability that a primary has a counterpart in the secondary catalogue: `lr_counterpart_fraction`, or fitted by EM when that is not given. torchsky's default exclusive model also discounts $LR_{ij}$ by the probability that no other primary takes $j$; this changes the result only where primaries share candidates. `matches="best"` keeps each primary's highest-reliability candidate.

torchsky 0.6.0 computes that probability by belief propagation, which is exact where primaries share one candidate and approximate where they share two or more. In a simulated field with about one source per search circle, the reliabilities of competing primaries were off by a few per cent on average and by up to 0.4. Isolated pairs are exact.

---

### B. Bayesian pairwise probabilistic qualifier (`probabilistic=True`)

`p_match` compares the hypothesis that a pair is one source, $H_{\text{match}}$, with chance alignment inside the search disc, $H_{\text{bg}}$. It is computed on the final pairs of the pairwise matcher (after `matches` and `post_match_filter`), each pair on its own: it is not normalised over competing candidates. Both catalogues need positional errors or `default_pos_error_arcsec`. `prior_columns` alone also requests it.

#### 1. Positional likelihoods

With the radial errors $\sigma_1, \sigma_2$ of [section 4B](#b-sigma-adaptive-matching-match_methodscaled-positional-errors), the per-axis variance is $\sigma_{\text{eff}}^2 = (\sigma_1^2 + \sigma_2^2)/2$ and

$$
p(\theta \mid H_{\text{match}}) = \frac{1}{2\pi\sigma_{\text{eff}}^2}\exp\left(-\frac{\theta^2}{2\sigma_{\text{eff}}^2}\right), \qquad p(\theta \mid H_{\text{bg}}) = \frac{1}{\pi R^2}
$$

#### 2. Photometric terms

Each `prior_columns` entry adds the magnitude-difference log likelihood ratio that `macauff` uses ([section 11](#11-empirical-separation-model-match_methodauf-match_methodmacauff)): with $\Delta m = m_1 - m_2$,

$$
\ln\Lambda_k = \ln \mathcal{N}(\Delta m_k;\, 0,\, \sigma_{m,k}) - \ln b_k(\Delta m_k)
$$

where $b_k$ is the density of $\Delta m_k$ over random pairs of the two catalogues. A pair missing the column on either side gets $\ln\Lambda_k = 0$ (no photometric evidence). The column must hold the same quantity in both catalogues.

#### 3. Posterior

With equal prior odds,

$$
p_{\text{match}} = \frac{1}{1 + \exp\left(-\left[\ln p(\theta \mid H_{\text{match}}) - \ln p(\theta \mid H_{\text{bg}}) + \sum_k \ln\Lambda_k\right]\right)}
$$

---

### C. Simultaneous $N$-way association (`nway_match`, `match_method="likelihood-ratio"` with $N \ge 3$)

Chaining pairwise matches ($A \times B \times C$) accumulates false associations and depends on catalogue order. The $N$-way association (nway-style, computed by torchsky's `associate_many`) scores, for each primary source (catalogue 1), every combination of one gated counterpart **or none** per other catalogue. A source missing from one survey is a hypothesis, not a lost match.

#### Hypothesis weight

A hypothesis $h$ with present secondary catalogues $S$ has weight

$$
w_h = \prod_{c \in S}\frac{\pi_c\,\rho_c}{\nu_c}\prod_{c \notin S}(1 - \pi_c)\; M_S
$$

- $M_S$ is the exact Gaussian marginal likelihood that all present positions (the primary's included) come from one true position with a flat prior, using each row's full $2\times 2$ covariance (Budavári & Szalay 2008, eq. 18, generalised from isotropic errors). Every catalogue needs positional errors or `default_pos_error_arcsec`.
- $\pi_c$ is catalogue $c$'s completeness times the gate acceptance $1 - 10^{-4}$. The completeness is fitted by EM unless `lr_counterpart_fraction` gives it.
- $\nu_c$ is catalogue $c$'s background surface density over its footprint, built as in [section 6A](#a-sutherland--saunders-1992-likelihood-ratio-match_methodlikelihood-ratio).
- $\rho_c = q_c/b_c$ is the photometric ratio of the member (1 without terms): the secondary's magnitude (`lr_magnitude_column`, or `lr_magnitude_column_<n>` for catalogue $n$), the colour against `lr_primary_magnitude_column`, and, for `nway_match`, one colour term secondary − primary per `prior_columns` entry. Each is a histogram ratio learnt by EM, as in [section 6A](#a-sutherland--saunders-1992-likelihood-ratio-match_methodlikelihood-ratio).

Candidates pass the same $\chi^2_2$ gate ($p = 10^{-4}$) and the `radius_arcsec` ceiling. A secondary catalogue with no gated pair is left out (completeness 0). Each secondary source is the counterpart of at most one primary. With torchsky 0.6.0 the posteriors under that constraint are approximate where primaries compete for the same sources, and in crowded fields can be far off (by up to 0.98 in a simulated field of four catalogues with about one source per search circle); a few such fields stop with "did not settle". Reduce `radius_arcsec`, or treat the probabilities of competing primaries as a ranking. Every hypothesis is enumerated; more than the computer's memory holds is an error.

`match_method="likelihood-ratio"` with three or more catalogues accepts `keep_rows="matched"` or `"all-from-1"` (which adds a null-score row for each primary without a counterpart) and rejects `post_match_filter`, `extra_distance_columns`, `prior_columns`, `probabilistic`, `diagnostics` and `columns_<n>`.

#### Outputs

One row per hypothesis with at least one counterpart (`matches="best"`: the primary's MAP hypothesis only), ordered by primary and decreasing posterior:

- `p_match` (`nway_match`) or `reliability` (`match_method="likelihood-ratio"`): the hypothesis posterior, normalised over all of the primary's hypotheses including "no counterpart".
- `log_lr`: $\ln(w_h / w_\emptyset)$ with the completeness priors divided out, $\prod_{c\in S}\rho_c\, M_S / \prod_{c\in S}\nu_c$. With two catalogues this is the pairwise `match_method="likelihood-ratio"` likelihood ratio, and the posterior equals its reliability.
- `p_any`: probability that the primary has at least one counterpart; `nway_best`: the hypothesis is the primary's MAP one.
- `sep_arcsec_<k>`: separation of catalogue $k$'s member from the primary ($k \ge 2$; null when absent).

---

## 7. Machine learning matchers (`match_method="ml"`, `match_method="xgb"`)

The classifiers are trained on the fly from pseudo-labels derived from the candidates themselves, or loaded from a saved model. Their scores rank candidates; they are not calibrated probabilities. `ml` needs scikit-learn ≥ 1.4 and `xgb` needs XGBoost ≥ 2 (`pip install 'xmatcher[ml]'`); both require `ml_color_columns`.

```mermaid
flowchart TD
    A["Candidate pair (i, j)"] --> B["Features"]
    B --> F1["θ / sqrt(σ₁² + σ₂²)"]
    B --> F2["|m₁ₖ - m₂ₖ| and missing flag"]
    B --> F3["ln(1 + secondary density)"]
    F1 --> C["Classifier (RF / XGBoost)"]
    F2 --> C
    F3 --> C
    C --> D["Out-of-fold score in [0, 1]"]
```

### Features

For each candidate pair:

1. **Normalised separation**: $\theta / \sqrt{\sigma_1^2 + \sigma_2^2}$, with the radial errors of [section 4B](#b-sigma-adaptive-matching-match_methodscaled-positional-errors) (0.5″ when a catalogue has none).
2. **Local density**: the number of secondary sources within $2R$ of the primary, divided by $\pi(2R)^2$ (arcsec⁻²), entered as $\ln(1 + \rho)$.
3. **Photometric differences**: for each `ml_color_columns` entry, $|m_{1,k} - m_{2,k}|$ in the column's units, and a 0/1 flag set when either value is missing. A missing difference stays missing (both classifiers handle it natively); it is never a perfect match.

No feature is rescaled per run, so a saved model applies to other data.

### Training and scoring

- **Pseudo-labels**: per primary, the candidate with the smallest normalised separation is positive; every other candidate is negative. Up to 1000 random primary/secondary pairings separated by more than $10R$ (fixed seed) are added as further negatives.
- **Out-of-fold scores**: the primaries are split into 5 folds (fixed seed), and each pair is scored by a model trained on the other four, never by one that saw its own label.
- **Models**: `match_method="ml"` is scikit-learn's `RandomForestClassifier` (100 trees, depth 6, balanced class weights); `match_method="xgb"` is XGBoost's `XGBClassifier` (100 trees, depth 4).
- **Too little to learn from**: fewer than 10 primaries with candidates, or a fold whose model would see no negative, is an error: match more sources, or load a trained model.
- **Model files**: `ml_model_path` / `xgb_model_path` (CLI `--ml-model-path` / `--xgb-model-path`). An existing file is loaded and scores every pair; it must be an xmatcher model for the same matcher and feature list, or the match fails. Otherwise a model trained on all pairs is written there atomically, with its matcher, feature list, radius and xmatcher version. Model files are pickles: load only files you trust.

Because the positive labels are nearest neighbours, a trained model learns the nearest-neighbour choice, corrected by the photometry and density.


---

## 8. Graph clustering: Friends-of-Friends (`fof_match`)

Friends-of-Friends takes the transitive closure of pairwise matches: if $A$ matches $B$ and $B$ matches $C$, all three form one bundle.

```mermaid
graph TD
    A["Survey 1 (Primary)"] ---|"θ &le; R"| B["Survey 2"]
    B ---|"θ &le; R"| C["Survey 3"]
    A -.-|"Transitive Closure"| C
    style A fill:#e1f5fe,stroke:#0288d1
    style B fill:#f3e5f5,stroke:#7b1fa2
    style C fill:#e8f5e9,stroke:#388e3c
```

### Procedure

1. **Edges**: for every pair of catalogues, all matches with `matches="all"` (any other `matches` is rejected): the `fast` engine with the matcher's filter, or the `ray` engine with `engine="ray"`. Edges join sources of different catalogues only.
2. **Components**: `scipy.sparse.csgraph.connected_components`, $O(|V| + |E|)$. Components are numbered in order of their lowest node, so a bundle's id is fixed by its first primary row.
3. **Bundles**: components with at least one primary source are kept, one row each. The first primary row's columns are kept unchanged. For each other catalogue, float columns are NaN-ignoring means, RA/Dec are averaged as unit vectors, and every other column takes the first member's value with its dtype (so int64 IDs are never cast to float).

---

## 9. Provenance identity: deterministic association (`xmatch.association.v1`)

Graph components change as releases are added: they split, merge and drift. `xmatch.association.v1` therefore records evaluated source/candidate pairs, not permanent object identities. The normative contract, including release directories, component memberships and crosswalks, is [Association Contract v1](association-v1.md).

```mermaid
flowchart LR
    A["Evaluated pair record"] --> B["association_id<br/>(SHA-256 of canonical identity JSON)"]
    B --> C["associations.jsonl<br/>strictly ordered by association_id"]
    C --> D["manifest.json<br/>record count, checksum, release_id"]
    D --> E["Component release<br/>memberships.jsonl"]
    D --> F["Member-equivalence release<br/>equivalences.jsonl"]
```

### Record identity

$$
\texttt{association\_id} = \texttt{"xmatch.association.v1:"} \,\|\, \operatorname{hex}\left(\operatorname{SHA\text{-}256}(\operatorname{JSON}_{\text{canonical}}(I))\right)
$$

where $I$ holds `schema_version`, `evidence_id`, `source_id`, `candidate_id`, `method`, `method_version`, `evaluation_epoch_jyear`, the sorted `input_release_ids`, `software_version` and `parameters_sha256`, serialised with sorted keys and no whitespace. Changing any of them gives a new ID. The separation, decision, score and flags are not part of the identity.

### Integrity

- **Checksums**: each release manifest records the row count and SHA-256 of its JSONL file, and its own ID is the SHA-256 of that identity.
- **Fail-closed validation**: a modified byte, a non-canonical line, a count mismatch, or an ordering violation is an error.
- **Lineage**: component releases name parent components explicitly; a member-equivalence release maps members one-to-one between input-release namespaces, so splits and merges are not hidden behind changed identifiers.

---

## 10. Systematics & score interpretation

### 1. Non-Gaussian error tails

Gaussian matchers (`scaled-positional-errors`, `error-ellipse`, `likelihood-ratio`, `p_match`) underweight outliers produced by turbulence, blends, diffraction spikes and unmodelled jitter.
> [!TIP]
> For ground-based surveys, combine `scaled-positional-errors` with a conservative `radius_arcsec` so that rows with underestimated errors are still bounded.

### 2. Differential chromatic refraction (DCR)

The atmosphere refracts blue light more than red: at $45^\circ$ from the zenith, the $u$- and $z$-band images of one star are about 2 arcsec apart. The astrometric calibration of each band removes the part common to all stars. What remains depends on the source's spectrum within the band: typically tens of milliarcseconds, most in the blue bands and for sources unlike the calibrating stars, such as quasars.
> [!NOTE]
> When matching a blue band observed from the ground (SDSS $u$) at high airmass, keep search radii wider than the expected chromatic offset. Space telescopes (GALEX, Gaia, WISE) have none.

### 3. Crowded fields

For a source density $\rho$, the probability of at least one unrelated source within radius $R$ is

$$
P(\ge 1 \text{ false match}) = 1 - \exp\left(-\pi R^2\rho\right)
$$

When $\pi R^2\rho \approx 1$, position alone does not identify counterparts.
> [!IMPORTANT]
> In crowded fields, do not rely on `matches="best"` by distance alone. Use `extra_distance_columns`, `match_method="likelihood-ratio"`, or `match_method="xgb"` to add photometric information.

### 4. Score columns

| Column | Range | Meaning |
|---|---|---|
| `sep_arcsec` | $[0, 648000]$ | Great-circle separation in arcsec after any epoch propagation. |
| `sep_arcsec_<k>` | $[0, 648000]$ | $N$-way: separation of catalogue $k$'s member from the primary. |
| `log_lr` | $(-\infty, \infty)$ | Natural log of the likelihood ratio of the counterpart (or $N$-way hypothesis) against "no counterpart"; higher favours a match. |
| `reliability` | $[0, 1]$ | `match_method="likelihood-ratio"` posterior under the stated completeness prior and background model. |
| `p_match` | $[0, 1]$ | Pairwise: posterior under equal prior odds and a uniform background in the search disc, not normalised over competing candidates. `nway_match`: posterior of the $N$-way hypothesis. |
| `p_any` | $[0, 1]$ | $N$-way: probability that the primary has at least one counterpart. |
| `nway_best` | boolean | $N$-way: the row is the primary's MAP hypothesis. |
| `ml_score` / `xgb_score` | $[0, 1]$ | Classifier score, out of fold unless a saved model is loaded; useful for ordering, not a calibrated probability ([section 7](#7-machine-learning-matchers-match_methodml-match_methodxgb)). |
| `auf_prob` | $[0, 1]$ | `match_method="auf"` empirical score ([section 11](#11-empirical-separation-model-match_methodauf-match_methodmacauff)). |
| `macauff_prob` | $[0, 1]$ | `match_method="macauff"` score combining `auf_prob` odds with magnitude-difference likelihood ratios. |

`scaled-positional-errors` and `error-ellipse` rank internally by normalised separation and $d_{\text{M}}^2$ but write only `sep_arcsec`.

With `diagnostics=True` (CLI `--diagnostics`), each pair also gets four
ambiguity columns, counted over every admitted candidate before `matches`
keeps the best or one-to-one pairs:

| Column | Range | Meaning |
|---|---|---|
| `n_within` | $\ge 1$ | Admitted candidates of the pair's primary. |
| `second_sep_arcsec` | $[0, R]$ or null | Separation of the primary's nearest *other* candidate; null when it has none. |
| `shared_right_count` | $\ge 1$ | Primaries that admit the pair's secondary. |
| `chance_match_prob` | $[0, 1]$ | $1 - e^{-\pi s^2 n_{\text{bg}}}$: the probability that an unrelated secondary lies within the pair's separation $s$, with $n_{\text{bg}}$ the secondary density in the annulus $[R, \max(5R, R + 10'')]$ around the primary, plus one source at the mean density of all the primaries' annuli: never 0, however sparse the field. |

A pair with `n_within = 1`, `shared_right_count = 1` and a small
`chance_match_prob` is unambiguous. Two-catalogue in-memory matches only:
the bounded-memory and Ray engines and multi-catalogue matches reject it, and
a HATS input is matched globally.

---

## 11. Empirical separation model (`match_method="auf"`, `match_method="macauff"`)

These matchers are named after the astrometric uncertainty function (AUF) of Wilson & Naylor (2017) and the macauff package, but they implement a simpler empirical model, described here. They do not perturb sources or model blends.

### `auf`

1. The background density $n_{\text{bg}}$ (arcsec⁻²) is the number of secondary sources in the annulus $[R, \max(5R, R + 10'')]$ around every primary, divided by the annuli's total area. It follows the secondary's density inside the primary's footprint.
2. The candidate separations are histogrammed in $\min(40, \max(4, \lfloor\sqrt{K}\rfloor))$ linear bins over $[0, R]$, for $K$ candidate pairs. The expected background count in a bin $[r_{\text{lo}}, r_{\text{hi}}]$ is $B = N_1\,n_{\text{bg}}\,\pi(r_{\text{hi}}^2 - r_{\text{lo}}^2)$.
3. The fraction of counterparts in a bin with $H$ candidates is $(H - B)/H$, fitted non-increasing in $r$ (isotonic regression weighted by $H$) and then clipped to $[0, 1]$, and each pair takes its bin's value as `auf_prob`.

A field with no excess of close pairs over the background scores near 0; no other score replaces it. Each candidate is scored on its own: one primary's probabilities are not normalised together.

### `macauff`

For each `macauff_magnitude_columns` entry, with $\Delta m = m_1 - m_2$:

- $P(\Delta m \mid \text{match})$ is a Gaussian density with $\sigma = \sqrt{\sigma_{m,1}^2 + \sigma_{m,2}^2}$ from `<column>_err` columns when both catalogues have them (rows without a finite positive error, and catalogues without the columns, use 0.1 mag);
- $P(\Delta m \mid \text{no match})$ is a histogram, in 0.1 mag bins with half a count added to every bin, of $\Delta m$ over 20,000 random pairings of the two catalogues' finite values (fixed seed); beyond the sampled range it is that half count;
- the log of their ratio is added to $\operatorname{logit}(\texttt{auf\_prob})$, all in log space, so an extreme $\Delta m$ keeps its full Gaussian penalty.

`macauff_prob` is the logistic of the sum. A pair missing a magnitude on either side gets no evidence from that column. Without flux columns it equals `auf_prob`.
