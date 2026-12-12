# Hierarchical Longest Common Traversal Sequence
Also called: HLCTS
## Overview
HLCTS is a hierarchical extension of the Simple Longest Common Traversal Sequence (SLCTS) method [S1, unofficial]. It matches traversal histories to create a common traversal history for multiple rays, allowing the incremental construction of common sequences [S1, unofficial]. It sets itself apart from SLCTS by supporting the accumulation of coherence across more than two rays, enabling the reuse of traversal state for a growing group of rays rather than just a pair [S1, unofficial]. It builds on [Hierarchical Traversal](896-hierarchical-traversal.md).
## How it works
**Inputs:** A set of rays with similar traversal paths and a previously constructed common traversal sequence [S1, unofficial].
**Outputs:** An updated common traversal sequence that covers the new ray and the existing group [S1, unofficial].
**Data Structures:** The HLCTS is represented as a sequence of traversal steps [S1, unofficial]. Each step references a node in the acceleration structure (e.g., an octree or BSP tree) [S1, unofficial]. The sequence maintains a `head` and a `tail` pointer [S1, unofficial].
**Steps:**
1. Match the traversal histories of two rays, $R_1$ and $R_2$, to create the first common traversal history, $HLCTS_1$ [S1, unofficial]. This involves identifying the longest common subsequence of leaves visited by both rays [S1, unofficial].
2. Match the traversal history of a new ray $R_3$ against the existing $HLCTS_1$ to construct $HLCTS_2$ [S1, unofficial].
3. Initial leaf nodes of HLCTS need not be matched against each other; they are simply copied into the common sequence [S1, unofficial]. This optimization applies specifically to HLCTS [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def longest_common_subsequence(seq_a, seq_b):
    """Returns the longest common subsequence of two traversal histories [G]."""
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = []
    i, j = m, n
    while i > 0 and j > 0:
        if seq_a[i - 1] == seq_b[j - 1]:
            lcs.append(seq_a[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return lcs[::-1]

def build_hlcts(history_a, history_b):
    """Constructs HLCTS1 from two ray traversal histories [S1, unofficial]."""
    common = longest_common_subsequence(history_a, history_b)
    # Initial leaves are copied without matching [G]
    initial_leaves = history_a[:1]
    return initial_leaves + common

def extend_hlcts(existing_hlcts, new_history):
    """Constructs HLCTS2 from an existing HLCTS and a new ray's history [S1, unofficial]."""
    common = longest_common_subsequence(existing_hlcts, new_history)
    # Initial leaves are copied without matching [G]
    initial_leaves = existing_hlcts[:1]
    return initial_leaves + common
```
**Parameters:** The method assumes rays exhibit similarities in their traversal paths [S1, unofficial]. Initial leaf nodes are copied rather than matched [S1, unofficial].
**Edge Cases:** If no common sequence of leaves exists between two rays, the common sequence is empty [S1, unofficial]. If the object is not found within the SLCTS, traversal must continue further using standard methods [S1, unofficial]. Not given in the sources.
## Subtopics

### LCTS for Hidden Surface Removal
This variant applies LCTS to Hidden Surface Removal where rays exhibit similarities [S1, unofficial]. It is chosen when rendering scenes with hidden surface removal where rays are spatially coherent, such as scanlines or patches [S1, unofficial].

### Simple Longest Common Traversal Sequence
This method optimizes ray shooting by finding the longest common sequence of leaves visited by two rays ($R_1$ and $R_2$) in a BSP tree, allowing subsequent rays to skip redundant traversal steps [S1, unofficial]. It is chosen when only a pair of rays needs optimization [S1, unofficial].

## Operating characteristics
Not given in the sources. Not given in the sources. In Hidden Surface Removal applications, traversal steps decrease by more than 60% and ray shooting time decreases by approximately 20% [S1, unofficial]. The method reduces redundant traversal steps by exploiting coherence among multiple rays [S1, unofficial]. Its speedup is dependent on scene content and resolution [S1, unofficial]. It requires rays to exhibit similarities [S1, unofficial]. It is used when rendering with ray grids or patches where rays are similar [S1, unofficial]. It is not used when rays are highly divergent or incoherent [G].
## Background
HLCTS was introduced by Vlastimil Havran and Jiří Bittner in their work on "LCTS: Ray Shooting using Longest Common Traversal Sequences" [S1, unofficial]. It is part of a broader concept of traversal coherence introduced in that work, which is not restricted to BSP trees only [S1, unofficial]. The method builds upon SLCTS and is designed to handle larger groups of rays hierarchically [S1, unofficial].
## Sources
[S1] LCTS: Ray Shooting using Longest Common Traversal Sequences, https://www.slideserve.com/liam/vlastimil-havran, fetched 2026-10-26 (unofficial)
