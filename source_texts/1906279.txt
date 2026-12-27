# conformalpred

Split-conformal prediction intervals for Stata's `regress` and `poisson`.

`conformalpred` wraps an ordinary regression and adds prediction intervals
that do not rest on normal or homoskedastic errors. It randomly splits the
estimation sample into a training part and a calibration part (half each by
default), refits the model on the training part, measures the absolute
prediction errors on the calibration part, and puts a band of plus or minus the calibration quantile
of those errors around every prediction. The new variables,
`cp_lower` and `cp_upper` by default, contain the interval bounds for every
observation the model can predict for, including observations whose outcome
is missing (useful for scoring a holdout).

The method is split-conformal prediction (Papadopoulos et al. 2002; Lei et al.
2018). Its coverage
result holds in finite samples and needs no distributional assumption:
because the error of a new observation drawn like the calibration data is
equally likely to have any rank among the calibration errors, an interval of
plus-or-minus the ceil((1-alpha)(n+1))-th smallest calibration error covers
the new outcome with probability at least 1-alpha. The only requirement is
exchangeability, meaning that new points are drawn like the calibration
points.

Version 0.1.2 supports `regress` (intervals around the linear prediction)
and `poisson` (intervals around the predicted count). Intervals have
constant width across observations; `logit` is excluded because a
plus-or-minus band around a predicted probability is not a meaningful
interval for a 0/1 outcome. The split is random, so set `seed()` whenever
you need reproducible bounds.

## Install

```stata
ssc install conformalpred
```

To install the development version from this repository instead:

```stata
net install conformalpred, from("https://raw.githubusercontent.com/ericabooth/conformalpred-stata-public/main/") replace
help conformalpred
```

Requires Stata 16.0 or newer. No dependencies.

## Quick start

```stata
sysuse nlsw88, clear
conformalpred, command(regress wage grade tenure) alpha(0.1) seed(20260706)
list wage cp_lower cp_upper in 1/5
display "half-width Q = " r(Q) ", target coverage = " r(coverage_target)
```

Options inside `command()` go after the comma as usual and are passed to
both fits, for example `command(regress wage grade tenure, vce(robust))`.

Options: `alpha(#)` miscoverage rate (default 0.05), `seed(#)` reproducible
split, `split(#)` training fraction (default 0.5), `prefix(name)` stub for
the generated variables (default `cp`).

## Stored results

| Result | Meaning |
| --- | --- |
| `r(Q)` | conformal quantile (interval half-width) |
| `r(alpha)` | miscoverage rate requested |
| `r(n_calib)` | number of calibration observations |
| `r(coverage_target)` | 1 - alpha |
| `r(n_train)` | number of training observations |
| `r(split)` | training fraction requested |
| `r(cmd)` | estimator used (`regress` or `poisson`) |
| `r(depvar)` | dependent variable |
| `r(prefix)` | prefix of the generated bound variables |

After the call, `e()` contains the training-half fit, not a full-sample fit.
If the command stops with an error, `e()` is as it was before.

## References

- Lei, J., M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman. 2018.
  Distribution-free predictive inference for regression. *Journal of the
  American Statistical Association* 113(523): 1094-1111.
- Papadopoulos, H., K. Proedrou, V. Vovk, and A. Gammerman. 2002. Inductive
  confidence machines for regression. In *Machine Learning: ECML 2002*,
  345-356. Berlin: Springer.

## Changelog

- **0.1.2** (2026-12-27): after an error, `e()` is as it was before the
  command. The rank of the calibration quantile is computed to 1e-9.
- **0.1.1** (2026-11-09): `command()` accepts estimation options such as
  `vce(robust)` and `exposure()`.
- **0.1.0** (2026-07-06): first release.

## Companion book

`conformalpred` is used in Chapter 7 of:

Booth, E. A., and E. Teas. January 2027. *Applied Program Evaluation Using Stata:
A Practical Workflow from Data to Deliverables*. Austin, TX: Applied Evidence Press.
<https://ericabooth.github.io/applied-evaluation-stata/>

## Author

Eric A. Booth, Sr Researcher, Texas 2036 (eric.a.booth@gmail.com).

## License

MIT. Copyright (c) 2026 Eric A. Booth. See `LICENSE`.
