# Oblivious Lookup Tables

Also called: Wamser et al. approach

## Overview
Oblivious Lookup Tables (OLT) are a method for evaluating arbitrary functions $f: X \rightarrow Y$ on encrypted data without revealing the input values, specifically designed to overcome the inability to use comparison or indexing operators in probabilistic Partially Homomorphic Encryption (PHE) schemes like Paillier [S1][S2, unofficial]. Unlike standard lookup tables that rely on array indexing (which requires equality checks or comparisons incompatible with encryption), OLTs map input scalars to output values using linear algebra operations—specifically dot products—that are supported by homomorphic addition and scalar multiplication [S1][S2, unofficial]. This enables privacy-preserving volume rendering where transfer functions can be applied to encrypted voxel data [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of domain values $X = \{x_1, x_2, \dots, x_n\}$ and a corresponding set of target values $Y = \{y_1, y_2, \dots, y_n\}$ (e.g., density values and their mapped color or opacity components) [S1][S2, unofficial].
*   **Output:** A lookup vector $\vec{l}$ that allows the evaluation of $f(x_i) = y_i$ via dot product [S1][S2, unofficial].

**Data Structures:**
1.  **Vandermonde Matrix ($V$):** An $n \times n$ square matrix where the $i$-th row $\vec{v}_i$ is constructed from the input value $x_i$ [S1][S2, unofficial].
    *   Layout: $\vec{v}_i = (1, x_i^1, x_i^2, \dots, x_i^{n-1})$ [S1][S2, unofficial].
    *   The matrix $V$ contains rows $\vec{v}_1, \dots, \vec{v}_n$ [S1][S2, unofficial].
2.  **Lookup Vector ($\vec{l}$):** A plaintext vector of size $n$ [S1][S2, unofficial].
3.  **Target Vector ($\vec{y}$):** A plaintext vector of size $n$ containing the desired output values $y_i$ [S1][S2, unofficial].

**Parameters:**
*   $n$: The number of entries in the lookup table, typically equal to the number of possible discrete input values (e.g., $n=256$ for 8-bit voxels) [S1][S2, unofficial].
*   $x_i$: The $i$-th input value from the domain $X$ [S1][S2, unofficial].

**Steps:**

1.  **Construct the Vandermonde Matrix $V$:**
    For each $i \in \{1, \dots, n\}$, compute the row vector $\vec{v}_i$:
    $$ \vec{v}_i = (1, x_i, x_i^2, \dots, x_i^{n-1}) $$
    Assemble these rows into the matrix $V$ [S1][S2, unofficial].

2.  **Solve for the Lookup Vector $\vec{l}$:**
    Solve the linear system:
    $$ V \cdot \vec{l} = \vec{y} $$
    Since $V$ is a Vandermonde matrix with distinct $x_i$, it has full rank and a unique solution exists [S1][S2, unofficial]. This step is performed once on plaintext data [S1][S2, unofficial].

3.  **Evaluate Lookup (Runtime):**
    To evaluate $f(x_k)$ for an input $x_k$:
    *   Compute the vector $\vec{v}_k = (1, x_k, x_k^2, \dots, x_k^{n-1})$ [S1][S2, unofficial].
    *   Compute the dot product:
        $$ f(x_k) = \vec{v}_k \cdot \vec{l} = y_k $$
    *   If the input $x_k$ is encrypted, the vector $\vec{v}_k$ must also be encrypted [S1][S2, unofficial]. The dot product is computed using homomorphic addition ($\oplus$) and scalar multiplication ($\otimes$) [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_olt(x_values, y_values):
    """
    Builds the oblivious lookup table vector l.
    x_values: list of n distinct scalar inputs [x1, ..., xn]
    y_values: list of n target outputs [y1, ..., yn]
    Returns: lookup vector l of size n
    """
    n = len(x_values)
    V = [[xi ** j for j in range(n)] for xi in x_values]
    # Solve V * l = y for l using standard linear algebra (e.g., Gaussian elimination) [G]
    # The sources do not specify the solver implementation [G]
    l = [0.0] * n
    # ... standard solver omitted ...
    return l

def evaluate_olt(encrypted_v_k, l):
    """
    Evaluates the lookup for an encrypted input vector v_k.
    encrypted_v_k: list of n encrypted values representing [1, x_k, ..., x_k^(n-1)]
    l: plaintext lookup vector
    Returns: encrypted scalar result y_k
    """
    # Dot product: sum(encrypted_v_k[i] * l[i])
    # Standard Python operators represent homomorphic operations here [G]
    result = encrypted_v_k[0] * l[0]
    for i in range(1, len(l)):
        result = result + encrypted_v_k[i] * l[i]
    return result
```

**Edge Cases and Pitfalls:**
*   **Encryption Limitations:** It is impossible to compute the vector $\vec{v}_i$ from an encrypted $x_i$ because it requires multiplying two encrypted numbers (e.g., $x_i \cdot x_i$), which Paillier encryption does not support [S1][S2, unofficial].
*   **Storage Overhead:** Storing the vectors $\vec{v}_i$ instead of scalar $x_i$ increases storage by a factor of $n$ [S1][S2, unofficial]. For 8-bit voxels ($n=256$), a $512^3$ volume encrypted with Paillier (2048-bit keys) grows from 64 GB to 16 TB, which is impractical [S1][S2, unofficial].
*   **Linear Independence:** The method requires all $x_i$ to be distinct to ensure $V$ is invertible [S1][S2, unofficial].

## Subtopics

### Density Range Emphasizing
A simplified transfer function approach for encrypted volume rendering that highlights specific density ranges rather than performing full alpha compositing [S2, unofficial]. It encodes voxel density as a vector, encrypts it, and computes a dot product with a plaintext emphasis vector [S2, unofficial].
*   **Definition:** Encodes each voxel's density value as a vector using an HSV-to-RGB conversion scheme, encrypts the vector components, and computes a dot product with a plaintext emphasis vector corresponding to the user-selected density range center [S2, unofficial].
*   **Steps:**
    1.  Encode density $d$ as a vector $v$ of dimension $d_{im}$ (e.g., 3 or 4) using an HSV-to-RGB conversion scheme [S2, unofficial].
    2.  Encrypt each component of $v$ using Paillier [S2, unofficial].
    3.  Define a plaintext emphasis vector $e$ centered on the target density [S2, unofficial].
    4.  Compute the dot product $v \cdot e$ [S2, unofficial].
    5.  Normalize the result so it lies in $[0, 1]$, with 1 at the emphasizing density [S2, unofficial].
*   **Parameters:** $\gamma$ defines the precision for approximating division of an encrypted number by a plaintext number $d$ via multiplication with reciprocal $(1/d \cdot 10^\gamma, -\gamma)$ [S2, unofficial].
*   **Pitfalls:** Cannot use alpha blending sample compositing because it requires multiplying two encrypted values, which is impossible with Paillier [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Pre-computation (solving $V \vec{l} = \vec{y}$) is $O(n^3)$ for matrix inversion or solving [S1][S2, unofficial]. Runtime evaluation requires computing a single dot product between the input vector and the lookup vector [S1].
*   **Memory Complexity:** The lookup vector $\vec{l}$ is $O(n)$ [S1][S2, unofficial]. The storage overhead for the volume data itself is $O(n)$ times larger if vectors $\vec{v}_i$ are stored instead of scalars $x_i$ [S1][S2, unofficial].
*   **Performance:** The method is computationally expensive due to the large vector lengths required for high-resolution domains (e.g., $n=256$) and the overhead of homomorphic operations [S1][S2, unofficial].
*   **Strengths:** Enables arbitrary function evaluation on encrypted data without revealing inputs [S1][S2, unofficial]. Compatible with Paillier PHE [S1][S2, unofficial].
*   **Limitations:** Impractical storage requirements for full volumes due to vector expansion [S1][S2, unofficial]. Limited to highlighting or simplified transfer functions due to inability to perform encrypted multiplication for compositing [S2, unofficial].

## Background
The method was introduced by Wamser et al. in their work on "oblivious lookup-tables" [S1][S2, unofficial]. It was developed to address the challenges of applying transfer functions to volume data encrypted with probabilistic Partially Homomorphic Encryption (PHE) schemes, specifically Paillier, which supports addition and scalar multiplication but not multiplication of two ciphertexts [S1][S2, unofficial]. The approach leverages the properties of Vandermonde matrices to create linearly independent vectors from scalar inputs, enabling function evaluation via dot products [S1][S2, unofficial].

## Sources
[S1] Homomorphic-Encrypted Volume Rendering, https://arxiv.org/abs/2009.02122v2, fetched 2026-10-26
[S2] Homomorphic-Encrypted Volume Rendering, https://www.computer.org/csdl/journal/tg/2021/02/09222562/1nTqvh6tnr2, fetched 2026-10-27 (unofficial)
