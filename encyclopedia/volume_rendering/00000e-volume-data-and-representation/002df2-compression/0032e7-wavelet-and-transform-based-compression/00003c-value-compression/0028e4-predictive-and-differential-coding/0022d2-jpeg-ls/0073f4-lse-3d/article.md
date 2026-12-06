# LSE-3D

Also called: LSE-3D coder, LSE-3D coding method, Least Square Estimation in 3-D

## Overview
LSE-3D is a lossless compression scheme for volumetric images that uses 3D adaptive least-square linear prediction for decorrelation and context-based Golomb-Rice entropy coding for residuals [S1, unofficial]. It is designed to be simple but efficient with low computational requirements, specifically for volumetric medical datasets [S1, unofficial]. Unlike wavelet-based schemes such as 3D-SPIHT and 3D QT-L, LSE-3D does not support resolution and quality scalability or progressive coding, but achieves similar compression efficiency with significantly lower computational cost (up to 50% less floating-point operations per voxel) [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volumetric image $S$ of bit precision $b$, where voxel values are in $[0, 2^b - 1]$ [S1, unofficial].
- Output: A compressed bitstream of prediction residuals [S1, unofficial].

**Data Structures:**
- **Voxel Grid:** 3D array of integers representing the volume [S1, unofficial].
- **Context Vector:** A vector of differences between adjacent voxels, quantized to determine the entropy coding context [S1, unofficial].
- **Prediction Coefficients:** A vector $\vec{\alpha}$ of size $N$ [S1, unofficial].
- **Training Window:** A vector $\vec{x}$ of size $M$ containing past voxel values used to compute coefficients [S1, unofficial].
- **Covariance Matrix:** An $N \times N$ matrix $C^T C$ used in coefficient calculation [S1, unofficial].

**Parameters:**
- $N$: The order of the linear predictor (number of nearest causal neighbors) [S1, unofficial].
- $M$: The size of the context used for linear coefficient assessment. Typical values are chosen around $N^2$ [S1, unofficial].
- $T$: A predefined threshold for prediction error. If the error does not exceed $T$, linear coefficients are not recalculated to reduce computational load. $T$ is bit-depth dependent [S1, unofficial].
- Number of models: 365 distinct probabilistic models (and corresponding Golomb-Rice codes) are used, selected based on the quantized context value [S1, unofficial].

**Steps:**

1. **Scan Order:** Voxels are scanned in raster order along slices. For a current voxel $S(m_o, n_o, p_o)$, a 3D causal neighborhood is defined using voxels $S(m, n, p)$ ordered by 3D Euclidean distance:
   $$d_{3-D} = \sqrt{(m-m_o)^2 + (n-n_o)^2 + (p-p_o)^2}$$
   The $k$-th nearest neighbor in the causal context is denoted as $S(i-k)$ [S1, unofficial].

2. **Linear Prediction:** Compute the predicted value $\hat{S}(i)$ using the $N$ nearest causal neighbors:
   $$\hat{S}(i) = \sum_{k=1}^N \alpha_k S(i-k)$$
   where $\alpha_k$ are the prediction coefficients [S1, unofficial].

3. **Coefficient Update (Conditional):**
   - Calculate the prediction error $e = \lfloor S(i) - \hat{S}(i) \rfloor$ [S1, unofficial].
   - If $|e| > T$, update the coefficients $\vec{\alpha}$:
     - Construct the training window vector $\vec{x} = [S(i-1) \dots S(i-M)]^T$ [S1, unofficial].
     - Construct the $M \times N$ matrix $C$ where $C_{m,n} = S(i-m-n)$ [S1, unofficial].
     - Compute $\vec{\alpha} = (C^T C)^{-1} C^T \vec{x}$ [S1, unofficial].
     - Use Cholesky decomposition to invert $C^T C$ (since it is definite positive) for half the computational cost of Gauss-Jordan elimination [S1, unofficial].
     - **Pitfall:** If $C^T C$ is singular, initialize $\alpha_k = 1/N$ for all $k$, assuming the prediction is the mean value of the context [S1, unofficial].
   - If $|e| \le T$, keep the previous coefficients [S1, unofficial].

4. **Error Representation:**
   - Represent the prediction error $e$ in modulo-$2^b$ range $[-2^{b-1}, 2^{b-1}-1]$. This allows recovery of $S$ without extra bits because $S$ is known to be in $[0, 2^b - 1]$ [S1, unofficial].

5. **Bias Correction:**
   - Estimate and remove the nonzero average value (bias) of the prediction error distribution for the current context before coding [S1, unofficial].

6. **Interleaving:**
   - Interleave positive and negative values of the prediction error to map the two-sided geometric distribution into a one-sided distribution of non-negative integers [S1, unofficial].

7. **Context Calculation:**
   - Calculate the context value by quantizing a vector of pixel differences $[d - b, b - c, c - a]$, where $a, b, c, d$ are adjacent pixels as defined in the standard context model [S1, unofficial].

8. **Entropy Coding:**
   - Estimate the prediction error distribution for the current context using errors from the past [S1, unofficial].
   - Select the appropriate Golomb-Rice code from the 365 models based on the estimated distribution [S1, unofficial].
   - **Run-mode:** When processing low entropy regions with null context value, simplify the algorithm to code only the run-length value [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class SingularMatrixError(Exception):
    pass

def cholesky_solve(A, b):
    """Solves Ax = b using Cholesky decomposition A = L L^T."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = (A[i][j] - s) / (L[j][j] if j < i else 1.0)
    # Forward substitution Ly = b
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    # Backward substitution L^T x = y
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[j][i] * x[j] for j in range(i + 1, n))) / L[i][i]
    return x

def lse_3d_encode(volume, N, M, T, bit_depth):
    """
    Encodes a volumetric image using LSE-3D.
    volume: 3D list of lists of lists of integers.
    N: Order of linear predictor.
    M: Size of training window.
    T: Error threshold for coefficient update.
    bit_depth: Bit precision b.
    Returns: compressed_bits list.
    """
    H, W, D = len(volume), len(volume[0]), len(volume[0][0])
    alpha = [1.0 / N] * N
    context_errors = {}
    gr_params = [0] * 365
    compressed_bits = []

    for p in range(D):
        for n in range(W):
            for m in range(H):
                S_i = volume[m][n][p]
                
                # 1. Get causal neighbors ordered by 3D Euclidean distance
                neighbors = get_causal_neighbors(volume, m, n, p, max(N, M), H, W, D)
                S_neighbors = [neighbors[k][2] for k in range(N)]
                S_training = [neighbors[k][2] for k in range(M)]
                
                # 2. Linear Prediction
                S_hat = sum(alpha[k] * S_neighbors[k] for k in range(N))
                
                # 3. Prediction Error
                e = math.floor(S_i - S_hat)
                
                # 4. Coefficient Update
                if abs(e) > T:
                    # Construct matrix C (M x N) where C[m][n] = S(i - m - n)
                    C = [[S_training[m + n]] for m in range(M) for n in range(N)]
                    C = [C[i*N:(i+1)*N] for i in range(M)]
                    
                    # Compute alpha = (C^T C)^-1 C^T x using Cholesky
                    CT_C = mat_mul(mat_transpose(C), C)
                    CT_x = mat_vec_mul(mat_transpose(C), S_training)
                    try:
                        alpha = cholesky_solve(CT_C, CT_x)
                    except SingularMatrixError:
                        alpha = [1.0 / N] * N
                            
                # 5. Modulo-2^b representation
                e_mod = e % (2**bit_depth)
                if e_mod >= 2**(bit_depth-1):
                    e_mod -= 2**bit_depth
                    
                # 6. Context Calculation
                a = volume[m-1][n][p] if m > 0 else 0
                b = volume[m][n-1][p] if n > 0 else 0
                c = volume[m-1][n-1][p] if m > 0 and n > 0 else 0
                d = volume[m][n][p-1] if p > 0 else 0
                diff_vector = [d - b, b - c, c - a]
                # Quantize context vector to index in [0, 364] [G]
                context_val = sum(abs(v) for v in diff_vector) % 365
                
                # 7. Bias Correction and Interleaving
                bias = estimate_bias(context_errors.get(context_val, []))
                e_corrected = e_mod - bias
                e_interleaved = interleave(e_corrected)
                
                # 8. Entropy Coding
                if context_val == 0:
                    # Run-mode: code run-length value [S1, unofficial]
                    run_length = count_consecutive_same_voxels(volume, m, n, p, H, W, D)
                    compressed_bits.extend(encode_golomb_rice(run_length, gr_params[0]))
                else:
                    if context_val not in context_errors:
                        context_errors[context_val] = []
                    context_errors[context_val].append(e_corrected)
                    gr_param = update_gr_param(context_errors[context_val])
                    gr_params[context_val] = gr_param
                    compressed_bits.extend(encode_golomb_rice(e_interleaved, gr_param))
                    
    return compressed_bits

def get_causal_neighbors(volume, m, n, p, count, H, W, D):
    neighbors = []
    for mp in range(p + 1):
        for np_ in range(W if mp < p else n + 1):
            for mp_ in range(H if (mp < p or np_ < n) else m + 1):
                if mp == p and np_ == n and mp_ == m:
                    continue
                dist = math.sqrt((mp - m)**2 + (np_ - n)**2 + (mp_ - p)**2)
                neighbors.append((dist, mp_, np_, mp))
    neighbors.sort(key=lambda x: x[0])
    return neighbors[:count]

def estimate_bias(errors):
    if not errors:
        return 0
    return sum(errors) / len(errors)

def interleave(e):
    if e >= 0:
        return 2 * e
    else:
        return -2 * e - 1

def count_consecutive_same_voxels(volume, m, n, p, H, W, D):
    val = volume[m][n][p]
    count = 1
    for i in range(1, min(m + 1, 100)):
        if volume[m-i][n][p] == val:
            count += 1
        else:
            break
    return count

def update_gr_param(errors):
    if not errors:
        return 0
    mean_abs_err = sum(abs(e) for e in errors) / len(errors)
    return max(0, int(math.log2(max(1, mean_abs_err))))

def encode_golomb_rice(value, param):
    q = value >> param
    r = value & ((1 << param) - 1)
    bits = []
    bits.extend([1] * q)
    bits.append(0)
    bits.extend([(r >> i) & 1 for i in range(param)])
    return bits

def mat_transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]
```

## Operating characteristics
- **Time Complexity:** The computational cost is dominated by the linear prediction and coefficient update. For low values of $T$, the coefficient update is performed frequently, but the use of Cholesky decomposition reduces the cost. The method delivers up to 50% less computational load than wavelet-based algorithms [S1, unofficial].
- **Memory Complexity:** Requires storing the volume, prediction coefficients, and error history for context estimation. The training window size $M$ affects memory usage [S1, unofficial].
- **Compression Efficiency:** Achieves similar coding performance to wavelet-based schemes (3D-SPIHT, 3D QT-L) for low values of $T$ [S1, unofficial]. Compression Efficiency (CE) is computed as:
  $$CE = \frac{\text{Orig. Image Size} - \text{Compressed Image Size}}{\text{Orig. Image Size}} \times 100$$
- **Strengths:** Low computational cost, simple implementation, good performance on medical volumetric data [S1, unofficial].
- **Limitations:** No resolution or quality scalability, no progressive coding [S1, unofficial]. Performance depends on the choice of parameters $N, M, T$ [S1, unofficial].
- **When to use:** When computational resources are limited and lossless compression of volumetric medical data is required [S1, unofficial].
- **When not to use:** When progressive transmission or scalability is needed [S1, unofficial].

## Background
LSE-3D was proposed by C. Alberola-López et al. from the Laboratorio de Procesado de Imagen, E.T.S.I. Telecomunicación, Univ. Valladolid, Spain [S1, unofficial]. It was presented as a novel lossless compression method for volumetric medical datasets, contrasting with existing wavelet-based methods [S1, unofficial]. The method was evaluated on MR, CT, PET, and ECHO volumes [S1, unofficial].

## Sources
[S1] A LOSSLESS COMPRESSION ALGORITHM BASED ON PREDICTIVE CODING FOR VOLUMETRIC MEDICAL DATASETS, https://openalex.org/W1543541545, fetched 2026-11-01 (unofficial)
