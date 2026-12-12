# Box Cover with Box Summaries

Also called: Bit string code word, Box Compression with Box Summaries, Box compression algorithm output, Indexed Vietoris-Rips Box Compression

## Overview
Box Cover with Box Summaries is the data structure and bit-string encoding produced by a box compression algorithm for voxelized vector fields [S1, unofficial]. It solves lossy compression by representing a set of vectors $X$ as a collection of boxes (clusters) $\mathcal{S}$, where each box is summarized by a polynomial approximation $f$ and an error bound $\varepsilon$ [S1, unofficial].

## How it works
**Inputs:**
- $X$: A set of $n$ vectors in a $(k, D)$-dimensional voxelized vector field [S1, unofficial].
- $f$: A piecewise multivariate polynomial object [S1, unofficial].
- $\varepsilon$: A lossy error bound ($\varepsilon > 0$) [S1, unofficial].

**Outputs:**
- A single bit string representing the box cover with box summaries data structure [S1, unofficial].

**Data Structures:**
The core structure is a tuple defined as $((\cdots, (Encode(R), \bullet, \cdots)_{R \in \mathcal{S}(X, f, \varepsilon)}, (\varepsilon^*, \varepsilon, f)))$ [S1, unofficial]. Here, $\mathcal{S}(X, f, \varepsilon)$ is the set of boxes covering $X$, $R$ is a box in $\mathcal{S}$, $Encode(R)$ is the encoded representation of the box, $\bullet$ represents delimiters, $\varepsilon^* := D(X, f, 2\varepsilon)/2$ is a derived error bound, and $D(X, f, 2\varepsilon)$ is the largest pairwise distance with respect to distortion $d_f$ on $X$ that is less than $2\varepsilon$ [S1, unofficial].

**Encoding Steps:**
1. **Compute $\varepsilon^*$:** Calculate $D(X, f, 2\varepsilon)$ by sorting all pairwise distances on $X$ with respect to $d_f$, then set $\varepsilon^* = D(X, f, 2\varepsilon) / 2$ [S1, unofficial].
2. **Encode Boxes:** For each box $R \in \mathcal{S}(X, f, \varepsilon)$, compute $Encode(R)$ [S1, unofficial].
3. **Encode Delimiters:** Encode the comma `,` as `00`, the opening parenthesis `(` as `01`, and the closing parenthesis `)` as `10` [S1, unofficial].
4. **Encode Components:** Encode each tuple component using $Bit(\cdot) \parallel 11$, which concatenates the component's bit string with the suffix `11` [S1, unofficial].
5. **Concatenate:** Concatenate all encoded components and delimiter bit strings to form the final single bit string [S1, unofficial].

**Formulas:**
The size of the resulting bit string is given by:
$$ \text{size}(\mathcal{C}(X, f, \varepsilon)) = |\mathcal{S}(X, f, \varepsilon)|(10r + 4\text{size}(n) + 2v(\text{size}(f), n, \text{size}(X)) + 5r + \text{size}(\varepsilon^*) + \text{size}(\varepsilon) + \text{size}(f)) $$
where $r$ is the constant number of bits to represent any delimiter, $\text{size}(n)$ is the bit size of $n$, $v(\text{size}(f), n, \text{size}(X))$ is the maximum number of bits to represent any vector entry in $X$ using $f$ for distortion $d_f$ at lossy bound $\varepsilon$, $\text{size}(\varepsilon^*)$ is the bit size of $\varepsilon^*$, $\text{size}(\varepsilon)$ is the bit size of $\varepsilon$, and $\text{size}(f)$ is the bit size of $f$ [S1, unofficial].

**Parameters:**
- The finite bit representation of $\varepsilon^*$ requires $\log(1/\varepsilon^*) = O(\text{size}(X)/n)$ bits [S1, unofficial].

**Pitfalls:**
- The box cover with box summaries data structure does not have a post-encoding $\Lambda$ of the box clusters, so it is not fully expressive of all possible encoders and the globally optimal solution may not be a box cover with box summaries [S1, unofficial].

## Subtopics

### [Polynomial Time Decompression](22144-polynomial-time-decompression.md)
Reconstructs a voxelized vector field from the compressed data structure. It uses a strict inequality constraint to ensure polynomial time complexity, distinguishing it from exact root-finding approaches.

## Operating characteristics
- **Time Complexity:** Computing $D(X, f, 2\varepsilon)$ takes $O(n^2 \log(n) + \text{size}(f)n^2)$ time, determined by sorting all pairwise distances on $X$ with respect to $d_f$ [S1, unofficial].
- **Memory/Size:** The size scales linearly with the number of boxes $|\mathcal{S}(X, f, \varepsilon)|$ and depends on the bit sizes of the polynomial $f$, the error bounds, and the vector entries per the size formula [S1, unofficial].
- **Strengths:** Provides a closed-form size estimate and ensures feasibility within polynomial time for finding $\varepsilon^*$ [S1, unofficial].
- **Limitations:** Not globally optimal because it lacks post-encoding of clusters [S1, unofficial].

## Background
The concept originates from the study of lossy compression for voxelized vector fields, specifically addressing the hardness of box covering [S1, unofficial]. It is based on the Indexed Vietoris-Rips Complex, which is monotonic: for $\varepsilon^* < \varepsilon < 1$, $iVR_{2\varepsilon^*}^{df}(X) \subseteq iVR_{2\varepsilon}^{df}(X)$ [S1, unofficial]. Furthermore, for $r$ in the range $[D(X, f, \varepsilon), 2\varepsilon]$, the complex is constant: $iVR_r^{df}(X) = iVR_{2\varepsilon}^{df}(X)$ [S1, unofficial].

## Sources
[S1] Compression of Voxelized Vector Field Data by Boxes is Hard, https://doi.org/10.48550/arxiv.2510.20801, fetched 2026-10-26 (unofficial)
