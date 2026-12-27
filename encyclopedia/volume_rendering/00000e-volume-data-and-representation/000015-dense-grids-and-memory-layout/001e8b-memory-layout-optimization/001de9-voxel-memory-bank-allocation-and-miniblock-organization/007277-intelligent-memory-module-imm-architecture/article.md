# Intelligent Memory Module (IMM) Architecture

Also called: DRAM Bank Interleaving, Volume Memory Architecture

## Overview
The Intelligent Memory Module (IMM) architecture is a hardware memory layout for volume rendering accelerators that maximizes DRAM Page Mode utilization for sequential ray traversal [S1]. It organizes voxel data into 32×64×32 subvolumes called P-blocks mapped to single DRAM pages, ensuring contiguous ray samples reside in the same page to avoid access conflicts [S1].

## How it works
**Inputs and Outputs**
*   **Input:** Ray traversal reference point coordinates $(P, Q, R)$, set type (S, A, B, or C), and coordinate least significant bits [S1].
*   **Output:** 8 sample addresses (one S-set) delivered per clock cycle, or wait states if page boundaries are crossed [S1].

**Data Structures and Layout**
The memory system uses 128 DRAM devices (2Mx8, 2048 rows × 1024 columns × 8 bits) totaling 256 MByte capacity [S1].
*   **Memory Unit:** A pair of DRAM devices forms one 16-bit memory unit [S1].
*   **Intelligent Memory Module (IMM):** 8 memory units are grouped into one IMM, each with independent address registers and control logic [S1].
*   **Volume Memory:** 8 IMMs build the complete volume memory [S1].
*   **Row Capacity:** One row across all 128 devices holds 1 Mbit, equivalent to 64K samples [S1].
*   **P-block:** A 32×64×32 subvolume of samples is placed into one DRAM page [S1].
*   **Cache:** A one-entry cache (fast register) is placed behind each memory unit to handle repeated accesses to the same sample without penalty [S1].

**Address Calculation**
Samples are grouped to avoid access conflicts using the least significant bits of their coordinates [S1]. The bank number $\beta$ is calculated as:
$$ \beta = (Z_0 \ll 2) | (Y_0 \ll 1) | X_0 $$
where $X_0, Y_0, Z_0$ are the least significant bits of the X, Y, and Z coordinates respectively [S1].

For tri-linear interpolation, the address function $\sigma$ transforms coordinates into 8 linear memory addresses based on the set type [S1]. Let $P, Q, R$ be the reference point coordinates and $P_0, Q_0, R_0$ their least significant bits [S1]. The coordinates $(u, v, w)$ for bank $\beta$ (bits $\beta_0, \beta_1, \beta_2$) are:

For an **S-set**:
$$
\begin{aligned}
u &= \lfloor P/2 \rfloor + P_0 \quad \text{for } \beta_0 = 0; \quad u = \lfloor P/2 \rfloor \quad \text{for } \beta_0 = 1 \\
v &= \lfloor Q/2 \rfloor + Q_0 \quad \text{for } \beta_1 = 0; \quad v = \lfloor Q/2 \rfloor \quad \text{for } \beta_1 = 1 \\
w &= \lfloor R/2 \rfloor + R_0 \quad \text{for } \beta_2 = 0; \quad w = \lfloor R/2 \rfloor \quad \text{for } \beta_2 = 1
\end{aligned}
$$
[S1].

For **A-sets**, the source specifies replacing the first line (u) and adding conditions for $\beta_1=1, \beta_2=1$ [S1]:
$$
\begin{aligned}
u &= \lfloor P/2 \rfloor + P_0 \quad \text{for } \beta_0 = 0; \quad u = (-1)^{P_0} + \lfloor P/2 \rfloor \quad \text{for } \beta_0 = 1 \\
v &= (-1)^{Q_0} + \lfloor Q/2 \rfloor \quad \text{for } \beta_1 = 1 \\
w &= (-1)^{R_0} + \lfloor R/2 \rfloor \quad \text{for } \beta_2 = 1
\end{aligned}
$$
[S1].

For **B-sets**, the source specifies replacing the second line (v) [S1]:
$$
\begin{aligned}
v &= \lfloor Q/2 \rfloor + Q_0 \quad \text{for } \beta_1 = 0; \quad v = (-1)^{Q_0} + \lfloor Q/2 \rfloor \quad \text{for } \beta_1 = 1
\end{aligned}
$$
[S1].

For **C-sets**, the source specifies replacing the third line (w) [S1]:
$$
\begin{aligned}
w &= \lfloor R/2 \rfloor + R_0 \quad \text{for } \beta_2 = 0; \quad w = (-1)^{R_0} + \lfloor R/2 \rfloor \quad \text{for } \beta_2 = 1
\end{aligned}
$$
[S1].

The final linear address $N(\beta)$ for column accesses is:
$$ N(\beta) = W_{7..1}(\beta) \times 2^7 + V_{4..1}(\beta) \times 2^3 + U_{3..1}(\beta) $$
[S1].

**Execution Steps**
1.  **Address Generation:** The ASQ generates coordinates for the next S-set based on ray direction and position [S1].
2.  **Bank Selection:** Calculate bank number $\beta$ for each of the 8 samples using coordinate least significant bits [S1].
3.  **P-block Check:** Verify if the set's coordinates map to the same 32×64×32 P-block page [S1].
4.  **Cache Check:** If accessing the same sample as the previous cycle, the one-entry cache provides data immediately [S1].
5.  **Page Mode Access:** If all samples are in the same P-block and the page is loaded, issue one set of addresses per clock cycle [S1].
6.  **High-Quality Mode:** S, A, B, and C sets are fetched within 4 clock cycles if no set crosses P-block boundaries [S1].
7.  **Write Cycle:** The host places 8 samples into bank data registers (sequentially or simultaneously) before completing a write [S1].
8.  **Page Miss Handling:** If a set spans multiple P-blocks, the scheduler halts the ASQ pipeline, inserts wait-states, sends a row access command to required banks, and issues the next read after two additional wait-states [S1].
9.  **Resample Detection:** If a resample location steps outside the 26-neighborhood of its predecessor, read operations become random accesses [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_imm_address(P, Q, R, set_type):
    P0, Q0, R0 = P & 1, Q & 1, R & 1
    addresses = []
    for beta in range(8):
        b0, b1, b2 = (beta >> 0) & 1, (beta >> 1) & 1, (beta >> 2) & 1
        # Base S-set logic
        u = (P >> 1) + (P0 if b0 == 0 else 0)
        v = (Q >> 1) + (Q0 if b1 == 0 else 0)
        w = (R >> 1) + (R0 if b2 == 0 else 0)
        # Set-type overrides [S1]
        if set_type == 'A':
            u = (P >> 1) + (P0 if b0 == 0 else (-1)**P0)
            if b1 == 1: v = (-1)**Q0 + (Q >> 1)
            if b2 == 1: w = (-1)**R0 + (R >> 1)
        elif set_type == 'B':
            if b1 == 1: v = (-1)**Q0 + (Q >> 1)
        elif set_type == 'C':
            if b2 == 1: w = (-1)**R0 + (R >> 1)
        # Linear address for column access [S1]
        N = (w >> 1) * 128 + (v >> 1) * 8 + (u >> 1)
        addresses.append(N)
    return addresses

def execute_imm_step(set_type, current_coords, prev_coords, prev_sample):
    # P-block is 32x64x32 [S1]
    pblock_x = current_coords[0] >> 5
    pblock_y = current_coords[1] >> 6
    pblock_z = current_coords[2] >> 5
    prev_pblock_x = prev_coords[0] >> 5 if prev_coords else None
    prev_pblock_y = prev_coords[1] >> 6 if prev_coords else None
    prev_pblock_z = prev_coords[2] >> 5 if prev_coords else None

    # Cache hit: same sample as previous cycle [S1]
    if prev_sample is not None and current_coords == prev_coords:
        return prev_sample

    # Resample outside 26-neighborhood triggers random access [S1]
    if prev_coords is not None:
        dx = abs(current_coords[0] - prev_coords[0])
        dy = abs(current_coords[1] - prev_coords[1])
        dz = abs(current_coords[2] - prev_coords[2])
        if dx > 1 or dy > 1 or dz > 1:
            return "random_access"

    # Page miss: set spans multiple P-blocks [S1]
    if prev_coords is not None and (pblock_x != prev_pblock_x or pblock_y != prev_pblock_y or pblock_z != prev_pblock_z):
        # Halts ASQ pipeline, inserts wait-states, sends row access command, waits 2 cycles [S1]
        return "page_miss_wait_states"

    # Page mode access: one set per clock cycle [S1]
    return "page_mode_fetch"
```

**Parameters**
*   **DRAM Organization:** 2Mx8 (2048 rows × 1024 columns × 8 bits) [S1].
*   **Total Devices:** 128 (using 16MBit technology) [S1].
*   **Memory Capacity:** 256 MByte [S1].
*   **Page Mode Cycle Time:** ~40ns [S1].
*   **Row Access Time:** ~60ns [S1].

**Edge Cases and Pitfalls**
*   **Cross-Page Access:** Sets distributed across multiple P-blocks trigger pipeline stalls and row access commands [S1].
*   **Random Access:** Resampling outside the 26-neighborhood forces random accesses, negating page mode benefits [S1].
*   **Synchronization:** The scheduler maintains bank synchronization without explicit inter-unit synchronization elements [S1].

## Operating characteristics
*   **Throughput:** One S-set is delivered per clock cycle in High-Speed mode as long as traversal remains within one P-block [S1].
*   **High-Quality Mode:** S, A, B, and C sets are fetched within 4 clock cycles if they do not cross P-block boundaries [S1].
*   **Load Performance:** One S-set can be loaded each clock, yielding a load time of ~0.35ms for a 256³ dataset [S1].
*   **Memory Footprint:** 256 MByte capacity for a 512³ dataset at 16 bits per sample [S1].
*   **Strengths:** Maximizes DRAM Page Mode usage; low latency for coherent ray traversal; efficient tri-linear interpolation set handling [S1].
*   **Limitations:** Performance degrades with frequent P-block crossings; requires complex address calculation logic; unsuitable for random access patterns [S1].
*   **When to use:** Sequential volume rendering with high traversal coherence [S1].
*   **When not to use:** Random access patterns, resampling outside local neighborhoods, or scenes with high discontinuity causing frequent P-block crossings [S1].

## Background
The architecture is described in the context of a voxel graphics subsystem; the COLOSSUS and COMET back ends were under development at the time of publication [S1]. It addresses memory bandwidth and latency bottlenecks in early volume rendering hardware by optimizing for ray casting and tri-linear interpolation access patterns [S1].

## Sources
[S1] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
