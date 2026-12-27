# Z-order based Maximum Coverage Viewpoint Selection

Also called: Dense View Selection, Z-order based greedy scheme

## Overview
Z-order based Maximum Coverage Viewpoint Selection (ZS) is a greedy algorithm designed to select a subset of at most $M$ viewpoints from a dense candidate set $V = \{V_1, \dots, V_N\}$ such that their union maximally covers the underlying 3D scene while avoiding redundant views [S1]. It addresses the problem that excessive dense input views negatively impact inference efficiency in Gaussian Splatting pipelines [S1]. Unlike random selection or other diversity metrics, ZS uses Z-order serialization of discretized 3D point clouds to quantify spatial coverage, ensuring that selected viewpoints provide the most novel geometric information [S1]. It builds on the Maximum K-Coverage framework [11482-diverse-view-selection-via-maximum-k-coverage.md] by introducing a specific spatial hashing mechanism for efficient coverage calculation [S1].

## How it works
**Inputs:**
- $V = \{V_1, \dots, V_N\}$: A set of $N$ candidate viewpoints [S1].
- $M$: The maximum number of viewpoints to select [S1].
- $\delta$: The grid cell size for discretizing 3D space [S1].

**Outputs:**
- $S$: The set of selected viewpoint indices [S1].
- $C$: The final set of covered grid cells (or its cardinality $|C|$) [S1].

**Data Structures:**
- $P_i$: The point cloud associated with viewpoint $V_i$ [S1].
- $\phi(p)$: Quantization function mapping a 3D point $p$ to integer grid indices: $\phi(p) = \lfloor p / \delta \rfloor$ [S1].
- $Z(k)$: Z-order encoding function mapping a multi-dimensional integer key $k$ to a 1D integer key, preserving spatial locality [S1].
- $S_i$: The set of Z-order encoded grid cells covered by viewpoint $V_i$: $S_i = \{ Z(\phi(p)) \mid p \in P_i \}$ [S1].
- $C$: A global set of covered Z-order keys, initialized to $\emptyset$ [S1].
- $H$: A max-heap storing tuples $(c, i)$, where $c$ is the coverage count and $i$ is the viewpoint index [S1].

**Algorithm Steps:**

1. **Initialization:** Initialize global coverage set $C \leftarrow \emptyset$, selected viewpoint index set $S \leftarrow \emptyset$, and max-heap $H \leftarrow \emptyset$ [S1].
2. **Preprocessing (Z-order Serialization):** For each candidate viewpoint $V_i$ where $i = 1$ to $N$:
   a. Obtain the associated point cloud $P_i$ [S1].
   b. Discretize the 3D space into a regular grid with cell size $\delta$ [S1].
   c. Map each point $p \in P_i$ to its grid cell using quantization $\phi(p/\delta) = \lfloor p/\delta \rfloor$ [S1].
   d. Serialize the grid cells into 1D keys using Z-order encoding $Z(\phi(p/\delta))$ [S1].
   e. Compute the set of encoded grid cells $S_i = \{ Z(\phi(p/\delta)) \mid p \in P_i \}$ [S1].
   f. Push the tuple $(|S_i|, i)$ into the max-heap $H$, where $|S_i|$ is the cardinality (number of unique grid cells) [S1].
3. **Iterative Selection:** For $k = 1$ to $M$:
   a. If $H$ is empty, break the loop [S1].
   b. Initialize a flag `found` $\leftarrow$ False [S1].
   c. While $H$ is not empty and `found` is False:
      i. Pop the tuple $(c, j)$ from $H$ representing the viewpoint with the largest initial coverage [S1].
      ii. Compute the marginal contribution $\Delta = S_j \setminus C$, which represents the new grid cells covered by viewpoint $V_j$ that are not already in $C$ [S1].
      iii. If $|\Delta| > 0$:
          - Update global coverage: $C \leftarrow C \cup \Delta$ [S1].
          - Add viewpoint $j$ to selected set: $S \leftarrow S \cup \{j\}$ [S1].
          - Set `found` $\leftarrow$ True [S1].
          - Break the inner while loop [S1].
   d. If `found` is False after the inner loop terminates (meaning the heap was exhausted without finding a viewpoint adding new coverage), break the outer loop [S1].
4. **Heap Rebuild:** After a successful selection in step 3:
   a. Initialize a new heap $H_{new} \leftarrow \emptyset$ [S1].
   b. While $H$ is not empty:
      i. Pop $(c, j)$ from $H$ [S1].
      ii. Recalculate the marginal coverage $\Delta_j = S_j \setminus C$ for the remaining viewpoint $V_j$ [S1].
      iii. If $|\Delta_j| > 0$, push the tuple $(|\Delta_j|, j)$ into $H_{new}$ [S1].
   c. Update $H \leftarrow H_{new}$ [S1].
5. **Return:** Return the selected viewpoint indices $S$ and the final coverage $|C|$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def z_order_encode(coords):
    """Standard 3D Morton code (Z-order) encoding for integer coordinates."""
    # [G] Standard bit-interleaving routine for 3D coordinates.
    x, y, z = coords
    # Interleave bits of x, y, z to form a single integer key.
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    x = (x | (x << 1)) & 0x5555555555555555
    y = (y | (y << 16)) & 0x0000FFFF0000FFFF
    y = (y | (y << 8)) & 0x00FF00FF00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F0F0F0F0F
    y = (y | (y << 2)) & 0x3333333333333333
    y = (y | (y << 1)) & 0x5555555555555555
    z = (z | (z << 16)) & 0x0000FFFF0000FFFF
    z = (z | (z << 8)) & 0x00FF00FF00FF00FF
    z = (z | (z << 4)) & 0x0F0F0F0F0F0F0F0F
    z = (z | (z << 2)) & 0x3333333333333333
    z = (z | (z << 1)) & 0x5555555555555555
    return (x | (y << 1) | (z << 2))

def z_order_max_coverage(V, M, delta):
    C = set()
    S = []
    H = []
    Si = {}

    # Preprocessing
    for i in range(len(V)):
        Pi = V[i].get_point_cloud()
        keys = set()
        for p in Pi:
            q = tuple(int(coord // delta) for coord in p)
            z_key = z_order_encode(q)
            keys.add(z_key)
        Si[i] = keys
        heapq.heappush(H, (-len(keys), i))

    for k in range(M):
        if not H:
            break
        found = False
        temp_popped = []

        while H and not found:
            neg_c, j = heapq.heappop(H)
            marginal = Si[j] - C
            if len(marginal) > 0:
                C.update(marginal)
                S.append(j)
                found = True
            else:
                temp_popped.append((neg_c, j))

        if not found:
            break

        Hnew = []
        for neg_c, j in temp_popped:
            marginal_j = Si[j] - C
            if len(marginal_j) > 0:
                heapq.heappush(Hnew, (-len(marginal_j), j))
        while H:
            neg_c, j = heapq.heappop(H)
            marginal_j = Si[j] - C
            if len(marginal_j) > 0:
                heapq.heappush(Hnew, (-len(marginal_j), j))
        H = Hnew

    return S, C
```

**Parameters:**
- $M$: Number of viewpoints to select. Typical values depend on the application; e.g., 16 views were used in evaluations on RealEstate10K [S1].
- $\delta$: Grid size for discretizing 3D space. Not given in the sources.

**Edge Cases and Pitfalls:**
- If the heap is exhausted without finding a viewpoint that adds new coverage, the selection process terminates early, indicating that remaining viewpoints are completely redundant [S1].
- The algorithm assumes point clouds $P_i$ are available for all candidate views [S1].
- Precision issues may arise in Z-order encoding if coordinates are not properly quantized or if the grid size $\delta$ is too small relative to the scene scale, leading to sparse coverage sets [G].

## Operating characteristics
**Measured Performance:**
- On RealEstate10K dataset (360x640, 16 input views selected from dense set): ZS achieves PSNR 29.13, SSIM 0.908, LPIPS 0.106, Time 0.498s [S1]. Compared to Random Selection (RS): PSNR 28.50, SSIM 0.897, LPIPS 0.118, Time 0.421s [S1]. Compared to No Selection (NA, all views): PSNR 29.44, SSIM 0.911, LPIPS 0.098, Time 1.891s [S1].
- On RealEstate10K dataset (256x256, 2 input views): ZS (referred to as "Ours" in context of view selection) achieves PSNR 27.89, SSIM 0.892, LPIPS 0.110 [S1]. Compared to NoPoSplat: PSNR 27.41, SSIM 0.884, LPIPS 0.116 [S1]. Compared to FLARE: PSNR 23.78, SSIM 0.801, LPIPS 0.191 [S1].

**Strengths and Limitations:**
- Strengths: Effectively reduces redundancy in dense views, improving inference efficiency while maintaining high reconstruction quality (PSNR/SSIM) [S1].
- Limitations: Requires point clouds for all candidate views. Not given in the sources.

## Background
The method was proposed in the paper "Z-Order Transformer for Feed-Forward Gaussian Splatting" [S1]. It is used in the context of Gaussian Splatting inference to handle dense input views efficiently [S1]. The approach is inspired by the Maximum K-Coverage problem from set theory [11482-diverse-view-selection-via-maximum-k-coverage.md].

## Sources
[S1] Z-Order Transformer for Feed-Forward Gaussian Splatting, https://doi.org/10.48550/arxiv.2605.13465, fetched 2026-11-03
