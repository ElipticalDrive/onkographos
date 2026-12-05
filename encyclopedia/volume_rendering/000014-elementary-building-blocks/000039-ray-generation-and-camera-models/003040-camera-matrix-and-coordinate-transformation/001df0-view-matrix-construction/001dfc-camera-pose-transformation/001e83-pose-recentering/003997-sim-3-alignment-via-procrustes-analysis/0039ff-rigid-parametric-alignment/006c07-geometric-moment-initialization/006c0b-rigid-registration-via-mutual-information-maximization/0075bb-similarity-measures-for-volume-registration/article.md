# Similarity Measures for Volume Registration

Also called: Correlation Ratio, Entropy Correlation Coefficient, Normalized Mutual Information, Tsallis Mutual Information

## Overview
This family defines quantitative metrics to evaluate the alignment between a floating (transformed) volume and a reference (target) volume by analyzing the statistical dependence of their intensity values [S1, unofficial]. It solves the problem of determining registration quality in monomodal 3D/3D scenarios, such as renal volume registration, where intensity distributions are similar but spatial alignment varies [S1, unofficial]. What sets this family apart from sibling methods like [Correlation](52-name.md) is its reliance on joint probability distributions and entropy-based formulations rather than linear intensity assumptions, making it robust for non-linear intensity relationships [G].

## Shared principles
All measures in this family are computed over the overlapping spatial domain $\Omega = \Omega_1 \cap \Omega_2$ of the two volumes $X$ and $Y$ [S1, unofficial]. The core mechanism involves constructing a 2D joint histogram and deriving probability distributions from it [S1, unofficial].

1. **Joint Histogram**: Compute $h_{XY}(i, j)$, the count of voxel pairs in $X$ and $Y$ having intensity combinations $(i, j)$, where $i \in [0, L_x-1]$ and $j \in [0, L_y-1]$ are the discrete intensity levels [S1, unofficial].
2. **Joint Probability**: Normalize the histogram to obtain the joint probability distribution:
   $$ p_{XY}(i, j) = \frac{h_{XY}(i, j)}{\sum_{i,j} h_{XY}(i, j)} $$ [S1, unofficial].
3. **Marginal Probabilities**: Derive marginal distributions by summing the joint probability over the respective dimensions:
   $$ p_X(i) = \sum_j p_{XY}(i, j) $$ [S1, unofficial].
   $$ p_Y(j) = \sum_i p_{XY}(i, j) $$ [S1, unofficial].
4. **Shannon Entropy**: Calculate entropy for any distribution $p$ using:
   $$ H(p) = -\sum_k p(k) \log(p(k)) $$ [G].
   Specifically, $H(X) = H(p_X)$, $H(Y) = H(p_Y)$, and the joint entropy $H(X, Y) = H(p_{XY})$ [G].

## Subtopics

### Mutual Information (MI)
MI measures the reduction in uncertainty about one image given knowledge of the other [G]. It is defined as:
$$ MI(X, Y) = H(X) + H(Y) - H(X, Y) $$ [S1, unofficial].
MI is the primary metric used in the parent method [Rigid Registration via Mutual Information Maximization](21006-rigid-registration-via-mutual-information-maximization.md) [S1, unofficial]. It is chosen when maximizing statistical dependence is required for monomodal data [G].

### Entropy Correlation Coefficient (ECC)
ECC normalizes MI by the geometric mean of the individual entropies:
$$ ECC(X, Y) = \frac{MI(X, Y)}{\sqrt{H(X)H(Y)}} $$ [S1, unofficial].
ECC is chosen when a normalized measure bounded between 0 and 1 is preferred to compare alignment quality across different datasets [G].

### Normalized Mutual Information (NMI)
NMI normalizes MI by the sum of the individual entropies:
$$ NMI(X, Y) = \frac{H(X) + H(Y)}{H(X, Y)} $$ [S1, unofficial].
NMI is often preferred over ECC in medical imaging because it is less sensitive to the size of the overlapping region and provides a stable baseline for optimization [G].

### Correlation Ratio
The correlation ratio $\eta^2$ measures the ratio of the variance of the conditional means to the total variance [G]. It is defined as:
$$ \eta^2(X, Y) = \frac{\sum_i p_X(i) (E[Y|X=i] - E[Y])^2}{Var(Y)} $$ [S1, unofficial].
where $E[Y|X=i]$ is the expected intensity in $Y$ for voxels with intensity $i$ in $X$ [G]. It is chosen when the relationship between intensities is assumed to be deterministic (functional) rather than stochastic [G].

### Tsallis Mutual Information
This variant uses Tsallis entropy $H_q(p) = \frac{1}{q-1}(1 - \sum_k p(k)^q)$ instead of Shannon entropy [S1, unofficial]. The specific formulation depends on the parameter $q$ [S1, unofficial]. It is chosen when heavy-tailed intensity distributions or non-extensive statistical mechanics models are appropriate for the data [G].

**Comparison on Real Data** [S1, unofficial]:
| Metric | DO | CR | NOM | RON |
| :--- | :--- | :--- | :--- | :--- |
| MI | 0.006139 | 26.083168 | 0 | 509.01 |
| NMI | 0.005268 | 26.083168 | 0 | 137.99 |
| ECC | 0.006133 | 26.083168 | 0 | 588.60 |

MI and NMI showed small advantages in distinctiveness (DO) and capture range (CR) compared to ECC, Correlation, and Tsallis [S1, unofficial]. All measures had 0 Accuracy (ACC) and 0 Number of Local Maxima (NOM) on synthetic data [S1, unofficial].

## Background
This family was implemented and evaluated in the context of a kidney preoperative planning system for rigid registration of renal volumes [S1, unofficial]. The work focuses on monomodal intra-subject registration where the organ is assumed rigid during the acquisition window [S1, unofficial]. The metrics were selected to optimize registration parameters using a Downhill Simplex optimizer [S1, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
