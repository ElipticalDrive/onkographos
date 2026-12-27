# Burrows-Wheeler Transform
Also called: BWT
## Overview
The Burrows-Wheeler Transform (BWT) is a reversible permutation scheme that re-sorts a block of data according to its context, organizing it into a compression-friendly format suitable for subsequent entropy coding [S1, S2]. It is discussed in surveys of compressed GPU-based direct volume rendering [S1, S2].
## How it works
The BWT operates on a block of input data, treating it as a string of symbols [G]. It generates a transformed string where identical characters tend to cluster together, facilitating efficient run-length encoding or move-to-front transforms before entropy coding [G].

**Inputs and Outputs:**
- Input: A block of data $S$ of length $N$, consisting of symbols from an alphabet $\Sigma$ [G].
- Output: A transformed string $L$ of length $N$, and an index $I$ indicating the original position of the first symbol of $S$ in the sorted cyclic shifts [G].

**Data Structures:**
- $S$: The input array of size $N$ [G].
- $T$: A list of $N$ strings, where each string is a cyclic left shift of $S$ [G].
- $L$: The output array of size $N$, where $L[i]$ is the last character of the $i$-th lexicographically smallest cyclic shift [G].
- $I$: An integer index $0 \le I < N$ [G].

**Steps:**
1. Generate all $N$ cyclic left shifts of $S$. Let $T[i]$ be the string starting at index $i$ of $S$ (wrapping around) [G].
   $$ T[i] = S[i] S[i+1] \dots S[N-1] S[0] \dots S[i-1] $$
2. Sort the list $T$ lexicographically [G].
3. Extract the last character of each sorted string to form $L$ [G].
   $$ L[i] = T[i][N-1] $$
4. Identify the index $I$ such that $T[I] = S$ [G].
5. Return $L$ and $I$ [G].

**Decoding:**
1. Construct the first column $F$ of the sorted cyclic shifts by sorting $L$ [G].
2. Use the "LF mapping" property to reconstruct $S$ from $L$ and $I$ [G]. The LF mapping allows jumping from a character in $L$ to its corresponding position in $F$ [G].
3. Iterate $N$ times to recover the original string [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Sources do not provide pseudocode; standard BWT algorithm follows [G].
def bwt_encode(S):
    N = len(S)
    # Generate all cyclic shifts and sort them lexicographically
    shifts = sorted([S[i:] + S[:i] for i in range(N)])
    # Extract last column L and find index I
    L = [shift[-1] for shift in shifts]
    I = shifts.index(S)
    return L, I

def bwt_decode(L, I):
    N = len(L)
    # Construct first column F by sorting L
    F = sorted(L)
    # Compute T mapping: T[i] is the row index in F corresponding to L[i]
    # Uses stable sort to handle duplicate characters correctly
    indices = sorted(range(N), key=lambda i: (L[i], i))
    T = [0] * N
    for new_idx, old_idx in enumerate(indices):
        T[old_idx] = new_idx
    # Reconstruct S by following the mapping from I
    S = [''] * N
    curr = I
    for i in range(N - 1, -1, -1):
        S[i] = L[curr]
        curr = T[curr]
    return "".join(S)
```

**Parameters:**
- Block size $N$: Not given in the sources. Typically chosen to balance memory usage and compression gain [G].

**Edge Cases and Pitfalls:**
- Memory usage: Storing all cyclic shifts explicitly requires $O(N^2)$ space. Efficient implementations use suffix arrays or implicit sorting to achieve $O(N)$ space [G].
- Alphabet size: Performance degrades if the alphabet is very large and sparse, as sorting becomes less effective at clustering [G].
- Precision: Cyclic shift generation and sorting must handle exact symbol equality; floating-point volume data should be quantized or discretized before transformation [G].

## Subtopics

## Operating characteristics
- **Time Complexity:** Sorting $N$ strings of length $N$ naively takes $O(N^2 \log N)$. Efficient implementations using suffix arrays or specialized sorting algorithms can achieve $O(N \log N)$ or $O(N)$ depending on the alphabet [G].
- **Memory Complexity:** Naive implementation requires $O(N^2)$ space. Efficient implementations require $O(N)$ space [G].
- **Measured Performance:** Komma et al. [KFDB07] compared BWT against other transforms for volume data compressibility [S1, S2].
- **Strengths:** Excellent at creating runs of identical symbols, which compress well with entropy coders. Reversible [G].
- **Limitations:** High memory overhead for large blocks if not implemented efficiently. Sorting cost can be significant for large datasets [G].
- **When to use:** When data exhibits strong local context redundancy and block-based compression is acceptable [G].
- **When not to use:** When memory is severely constrained or real-time encoding is required for very large blocks [G].

## Background
The Burrows-Wheeler Transform was introduced by Burrows and Wheeler as the basis for a family of compression algorithms [S1, S2]. It is discussed in surveys of compressed GPU-based direct volume rendering [S1, S2]. Komma et al. [KFDB07] specifically evaluated its compressibility for volume data [S1, S2].

## Sources
[S1] State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
