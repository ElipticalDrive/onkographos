# Distance-Based Thresholding


## Overview
Distance-based thresholding is a pruning technique used in wavelet-compressed signed-distance volumes to reduce coding size by removing coefficients that do not contribute to the reconstructed surface [S1, S2]. It prevents geometric errors by ensuring that only coefficients whose support intersects the zero-set (the surface) are retained [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: A wavelet-transformed signed-distance volume and the corresponding distance field values $d(\cdot)$ [S1, S2].
- Output: A pruned set of wavelet coefficients where insignificant values are set to zero [S1, S2].

**Parameters:**
- $r$: Radius of the bounding sphere for the wavelet support. This depends only on the lengths of the wavelet filters and the number of applications of those filters [S1].
- $s$: The sample location in the reconstructed volume corresponding to the center of the wavelet basis function [S1, S2].

**Steps:**
1. Iterate through each wavelet subband [S1, S2].
2. Determine the spatial support of the wavelets with respect to the reconstructed samples [S1, S2].
3. Compute the radius $r$ of a bounding sphere that contains the wavelet support [S1, S2].
4. For each wavelet coefficient in the subband:
    a. Compute the sample location $s$ in the reconstructed volume corresponding to the center of the wavelet basis function [S1, S2].
    b. Sample the distance value $d(s)$ at location $s$ [S1, S2].
    c. Perform the **Sphere Test**: If $d(s) > r$, the surface does not intersect the bounding sphere. Set the wavelet coefficient to zero [S2].
    d. If $d(s) \le r$, the surface may intersect the sphere [S2]. Perform the **Support Sign Test**: Examine the distance values at all sample points within the wavelet support [S2]. If all distance values in the support have the same sign (all positive or all negative), the surface does not pass through the support. Set the coefficient to zero [S2].
    e. Otherwise, retain the coefficient [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distance_based_thresholding(subbands, distance_field):
    """
    Prunes wavelet coefficients in a signed-distance volume based on spatial distance.
    
    Args:
        subbands: List of subbands. Each subband is a list of coefficient objects.
                  Each coefficient object has attributes: center (tuple), support (list of tuples).
        distance_field: Callable or grid lookup returning signed distance d(x, y, z).
        
    Returns:
        Pruned subbands with insignificant coefficients set to 0.
    """
    for subband in subbands:
        # Radius depends only on filter lengths and number of filter applications [S1]
        r = compute_support_radius(subband)
        
        for coeff in subband:
            s = coeff.center
            d_s = distance_field(*s)
            
            # Sphere Test
            if d_s > r:
                coeff.value = 0
                continue
            
            # Support Sign Test (only if sphere intersects)
            same_sign = True
            first_sign = None
            for pt in coeff.support:
                d_val = distance_field(*pt)
                if d_val == 0:
                    same_sign = False
                    break
                sign = 1 if d_val > 0 else -1
                if first_sign is None:
                    first_sign = sign
                elif sign != first_sign:
                    same_sign = False
                    break
            
            if same_sign:
                coeff.value = 0
            # Else: retain coefficient
```

**Edge Cases and Pitfalls:**
- **Spurious Components:** Aggressive thresholding can result in spurious surface components (new handles or islands) appearing in the distance field [S1, S2].
- **Lack of Formal Proof:** There is no formalism provided to prove that new components or handles are not added under this method [S1, S2].
- **Verification:** For complicated surfaces, a verification step is recommended that compares the original distance volume against the reconstructed distance volume after thresholding to warn of irregularities [S1, S2].
- **More Accurate Test:** A more accurate test explicitly checking distance samples in the wavelet support for zero-set membership was noted as potentially more expensive but was not implemented in the source [S1].

## Operating characteristics
- **Strengths:** Reduces coding size efficiently by removing geometrically irrelevant coefficients [S1, S2].
- **Limitations:** Risk of introducing topological errors (spurious components) [S1, S2]. No formal guarantee of topological preservation [S1, S2].
- **When to use:** When efficient compression of signed-distance volumes is required and some risk of topological error is acceptable or can be mitigated by verification [S1, S2].
- **When not to use:** When strict topological preservation is required without post-hoc verification [S1, S2].

## Background
Distance-based thresholding was introduced in the context of multiresolution distance volumes for progressive surface compression [S1, S2]. It is part of a system that stores surfaces as wavelet-compressed signed-distance volumes, enabling representation of surfaces with complex topology [Parent]. The method relies on the local support of wavelets in memory, which enables simple spatial tests to determine coefficient significance [S1, S2].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
[S2] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28
