# Adjacent self ratio with a physical anchor and AIC

Use this constant plateau model for the connected-quark study when selected.
Check the [local ratio_v4 product](local-products.md) before forming quotients.
For unpolarized \(u-d\), form the complex projected ratio
\(R_n=\operatorname{Re}R_{\mathrm{even},n}+i\operatorname{Im}R_{\mathrm{odd},n}\)
after direction and VDV averaging. Divide complex ratios at the same \(T,\tau\)
within the same bootstrap row. Preserve the parent ratio's sign and projection.

## Factors and reconstruction

For a declared physical threshold \(z_{\mathrm{cut}}\), choose the largest
available displacement \(n_\star=z_\star/a\) with \(n_\star a<z_{\mathrm{cut}}\).
Use a contiguous native grid from the local point through the anchor for the
adjacent product. A point at the threshold belongs to the fixed-anchor branch.
For \(n>0\), fit a complex constant to

\[
 A_n(T,\tau)=
 \begin{cases}
 R_n(T,\tau)/R_{n-1}(T,\tau), & 1\le n\le n_\star,\\
 R_n(T,\tau)/R_{n_\star}(T,\tau), & n>n_\star .
 \end{cases}
\]

Fit \(\operatorname{Re}R_0\) directly for the local amplitude when the local
imaginary part is identically zero. This model has no separate \(C_2\)
likelihood or energy-gap parameter. Fit the nonlocal Re and Im components as
two constants with one GLS covariance and one weight per candidate. Extract
the anchor by the adjacent chain. The first point beyond the anchor has the
usual adjacent denominator and is fitted once. Exclude the identity
\(R_{n_\star}/R_{n_\star}=1\) from the likelihood.

Let \(\widehat A_n^{(b)}\) denote the constant after candidate selection for
bootstrap row \(b\). Reconstruct the absolute bare amplitude by

\[
  M_n^{(b)}=
  \begin{cases}
  M_{n-1}^{(b)}\widehat A_n^{(b)}, & 1\le n\le n_\star,\\
  M_{n_\star}^{(b)}\widehat A_n^{(b)}, & n>n_\star .
  \end{cases}
\]

First average eligible fit constants for each factor in each replica, then
multiply within that replica. Save the optional locally normalized shape
\(M_n^{(b)}/\operatorname{Re}M_0^{(b)}\) alongside absolute amplitudes. Show
reconstructed bootstrap means with sample SD (ddof=1). Record which input
defines the separately fitted central estimate.

## Window and covariance rules

- Apply the [interval and cross-cut AIC rules](interval-aic.md) to each factor.
  Form it on the intersection of numerator and denominator masks. Changing
  cut only removes coordinates of this observable. Use the full available
  \(T\) window at the loosest cut as the common domain. Count each valid
  fitted real component before SVD, and include every full-\(T\) window
  in the registry. A window with one insertion coordinate has zero residual
  degrees of freedom here. Keep this status and give it zero AIC weight.
  A window with no coordinates is unavailable.
- Use one covariance estimated from the factor replicas per candidate. The
  documented run uses Schaefer–Strimmer correlation shrinkage and relative
  SVD cut \(10^{-8}\). Record rank, SVD, quality gates, per-replica weights,
  and the complex fallback SD \(\sqrt{\operatorname{SD}(\mathrm{Re})^2+
  \operatorname{SD}(\mathrm{Im})^2}\).
- Propagate quality and fallback along the entire reconstruction path.
  Keep a separate denominator diagnostic. In the documented run the warning
  thresholds are complex SNR \(<3\), or the 1% quantile of denominator
  modulus divided by its median \(<0.05\), anywhere in the candidate.
  Track the warning along the dominant candidate path separately from
  residual gates. Preserve original row ids. Verify raw telescoping on
  the common domain and reconstruct fitted factors independently before
  reporting.
- Cross-ensemble plots use native \(\lambda=2\pi Pn/L_s\), where both \(n\)
  and spatial extent \(L_s\) are in lattice units. Record the actual physical
  anchor and \(P_z\) for each ensemble. A plateau passing the residual gate
  still requires a separate test of excited-state sensitivity.

## Reproduction example

The 2026-12-01 study uses a strict \(0.65<Ta<0.90\,\mathrm{fm}\) interval
with \(T\) in lattice units, cuts 2, 3 and 4, a \(0.60\,\mathrm{fm}\) anchor
threshold, and gates \(\chi^2/\mathrm{dof}<1000\), \(Q>10^{-6}\).
These are settings for this run. The actual time lists are \([7,8]\) for
C24P29, \([8,9,10]\) for E32P29 and \([9,10,11]\) for F32P30. The native
anchors \(n_\star\) are 5, 6 and 7. C24P29 cut 4 contributes no positive-dof
candidate. The E32P29 cut 4 single-\(T=8\) window also has zero dof.

From the Diagram_GluonPDF workspace, use
`Fit_SKILL/Adjacent_Anchor_AIC_3ens_20261201/inputs.py` and `run.py`.
The former verifies the ratio snapshots and records the projected source
hashes when filling E32P29 \(P=5,T=8\). The latter fits C24P29 and E32P29
and verifies the archived F32P30 bare amplitudes before including them
in the comparison. The output directory is
`Fit_SKILL/artifacts/adjacent_anchor060_aic_3ens_unpolarized_ud_P345_T0p65to0p9_20261201`.
