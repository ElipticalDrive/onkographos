# Binary Swap Compositing

Also called: Binary Split Compositing, Binary Swap z-buffer reduction, Binary-Swap Method, MPI Binary-Swap, binary-swap merging

## Overview

Binary Swap Compositing is a parallel image compositing scheme for distributed-memory volume rendering that merges independently rendered sub-images from multiple processors into a final image using a hierarchical binary tree structure [S1][S3, S4, unofficial]. It solves the bottleneck of naive binary compositing, where processors become idle as the compositing tree height increases, by ensuring every processor participates in all stages of the process [S4, unofficial][S8]. Unlike naive methods that reduce the number of active processors by half at each level, Binary Swap splits the image plane between participating pairs, keeping all processors busy and decreasing the image size sent and composited at each stage [S3, S4, unofficial].

## How it works

**Inputs and Outputs:**
- **Input:** $N$ processors (where $N = 2^K$ for integer $K \ge 0$), each holding a local sub-image $I_{local}$ of size $W \times H$ generated from local ray-casting [S2][S3, S4, unofficial].
- **Output:** Each processor holds $1/N$ of the final composited image [S11].

**Data Structures:**
- **Image Plane:** A 2D array of color/opacity tuples $(C, \alpha)$ representing the pixel data [S3, S4, unofficial].
- **Stride:** An integer variable tracking the communication distance, initialized to 1 and doubled each stage [S3, S4, unofficial].
- **Partner Index:** Calculated via bitwise XOR of the processor's rank and the current stride [S4, unofficial].

**Parameters:**
- $N$: Total number of processors. Must be a power of two [S2][S3, S4, unofficial][S11].
- $K$: $\log_2 N$, the number of stages [S11].

**Algorithm Steps:**

1. **Initialization:** Each processor $p$ (where $0 \le p < N$) initializes its local image plane $I_p$ with the sub-image rendered from its assigned sub-volume [S3, S4, unofficial]. Initially, each processor holds the full image area, but effectively only the pixels corresponding to its assigned sub-volume are non-blank [S3, S4, unofficial].
2. **Stages Loop:** Iterate for $k$ from 0 to $K-1$ (total $K$ stages):
    a. **Calculate Stride:** Set $stride = 2^k$ [S3, S4, unofficial].
    b. **Identify Partner:** Calculate partner rank $p_{partner} = p \oplus stride$ (bitwise XOR) [S2][S3, S4, unofficial][S8].
    c. **Subdivide Image:** Split the current image plane $I_p$ into two equal halves [S3, S4, unofficial]. The split direction alternates between stages: Stage 0 splits along the X-axis (Left/Right halves), and Stage 1 splits along the Y-axis (Top/Bottom halves) [S8]. Subsequent stages alternate directions or follow a fixed pattern based on the tree structure [S8]. Let $I_{keep}$ be the half kept by processor $p$, and $I_{send}$ be the half sent to $p_{partner}$ [S8].
    d. **Exchange Data:** Send $I_{send}$ to $p_{partner}$ and receive $I_{recv}$ from $p_{partner}$ [S2][S3, S4, unofficial][S8]. Note: $I_{recv}$ corresponds to the half of $I_{p_{partner}}$ that $p_{partner}$ is sending.
    e. **Composite:** Perform front-to-back compositing of $I_{keep}$ and $I_{recv}$ to produce the new local image $I_p^{new}$ [S2][S3, S4, unofficial][S8]. The compositing order is determined a priori based on the spatial arrangement of the sub-volumes [S3, unofficial]. For each pixel $(x,y)$ in the kept half:
        $$ C_{new} = C_{keep} + (1 - \alpha_{keep}) \alpha_{recv} C_{recv} $$
        $$ \alpha_{new} = \alpha_{keep} + (1 - \alpha_{keep}) \alpha_{recv} $$
    f. **Update Local Image:** Set $I_p = I_p^{new}$ [S3, S4, unofficial].
3. **Completion:** After $K$ stages, each processor holds $1/N$ of the final image. If a single display is required, the final images from all processors are gathered [S8].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_swap_compositing(my_rank, num_processors, local_image):
    """
    Performs Binary Swap Compositing.
    
    Args:
        my_rank (int): The rank of the current processor (0 to num_processors-1).
        num_processors (int): Total number of processors (must be a power of 2).
        local_image (list of list of tuple): 2D array of (color, opacity) tuples.
            Represents the sub-image rendered by this processor. 
            Size is typically W x H, but sparse.
            
    Returns:
        list of list of tuple: The portion of the final image held by this processor.
    """
    import math
    
    if num_processors & (num_processors - 1) != 0:
        raise ValueError("Number of processors must be a power of two.")
        
    K = int(math.log2(num_processors))
    current_image = local_image
    height, width = len(current_image), len(current_image[0])
    
    for k in range(K):
        stride = 1 << k
        partner_rank = my_rank ^ stride
        
        # Determine split direction: alternates between X-axis and Y-axis
        split_axis = k % 2
        
        if split_axis == 0:
            # Split along X-axis (Left/Right)
            mid_x = width // 2
            my_left = [row[:mid_x] for row in current_image]
            my_right = [row[mid_x:] for row in current_image]
            
            if my_rank < partner_rank:
                # Keep Left, send Right. Receive partner's Left.
                send_data = my_right
                # MPI_Sendrecv(send_data, recv_data, partner_rank)
                recv_data = exchange_with_partner(partner_rank, send_data)
                current_image = composite_halves(my_left, recv_data)
            else:
                # Keep Right, send Left. Receive partner's Right.
                send_data = my_left
                # MPI_Sendrecv(send_data, recv_data, partner_rank)
                recv_data = exchange_with_partner(partner_rank, send_data)
                current_image = composite_halves(my_right, recv_data)
        else:
            # Split along Y-axis (Top/Bottom)
            mid_y = height // 2
            my_top = current_image[:mid_y]
            my_bottom = current_image[mid_y:]
            
            if my_rank < partner_rank:
                # Keep Top, send Bottom. Receive partner's Top.
                send_data = my_bottom
                # MPI_Sendrecv(send_data, recv_data, partner_rank)
                recv_data = exchange_with_partner(partner_rank, send_data)
                current_image = composite_halves(my_top, recv_data)
            else:
                # Keep Bottom, send Top. Receive partner's Bottom.
                send_data = my_top
                # MPI_Sendrecv(send_data, recv_data, partner_rank)
                recv_data = exchange_with_partner(partner_rank, send_data)
                current_image = composite_halves(my_bottom, recv_data)
                
    return current_image

def exchange_with_partner(partner_rank, send_data):
    # Placeholder for MPI_Sendrecv or MPI_Send/MPI_Recv.
    # In a real implementation, this handles bidirectional communication.
    pass

def composite_halves(keep_half, recv_half):
    """
    Performs front-to-back compositing of two halves.
    """
    result = []
    for row_k, row_r in zip(keep_half, recv_half):
        new_row = []
        for (c_k, a_k), (c_r, a_r) in zip(row_k, row_r):
            alpha_new = a_k + (1.0 - a_k) * a_r
            if alpha_new > 0:
                c_new = c_k + (1.0 - a_k) * a_r * c_r
            else:
                c_new = c_k
            new_row.append((c_new, alpha_new))
        result.append(new_row)
    return result
```

**Edge Cases and Pitfalls:**
- **Non-Power-of-Two Processors:** The standard XOR partner calculation fails if $N$ is not a power of two [S3, unofficial][S11]. Variants like Reduced Binary Swap or 2-3 Swap are required [S5, unofficial][S11].
- **Synchronization Overhead:** Each stage requires synchronization between partners [S1].
- **Sparsity:** In early stages, images are sparse. Transmitting full halves wastes bandwidth [S10]. Optimizations like bounding rectangles [S10] or run-length encoding (RLE) [S1] can be applied to reduce bandwidth.

## Subtopics

### [Binary-Swap with Run-Length Encoding and Static Load-Balancing (BSLC) Method](24198-binary-swap-with-run-length-encoding-and-static-load-balanci.md)
The Binary-Swap with Run-Length Encoding and Static Load-Balancing (BSLC) method is a compositing technique for sort-last-sparse parallel volume rendering that reduces communication overhead by compressing non-blank pixels using run-length encoding (RLE) and mitigates load imbalance through static interleaved array distribution. It distinguishes itself from standard binary-swap compositing by transmitting only encoded run-length codes and opaque pixel data rather than full subimage blocks, and from the Binary-Swap with Bounding Rectangle (BSBR) method by avoiding the per-stage overhead of calculating bounding rectangles.

### Local Pixel Merging (LPM)
Local Pixel Merging (LPM) is a compositing approach where the screen is partitioned into subregions, each assigned to a processor [S12, unofficial]. Processors gather ray-segment lists from other processors that contributed to their assigned pixels, merge these lists using a binary heap for k-way sorting, and then locally composite the sorted segments [S12, unofficial]. It differs from Binary Swap by performing a global merge of ray segments per pixel rather than a hierarchical pixel-block swap, suitable for unstructured grids where ray segments are distributed irregularly [S12, unofficial].

### Reduced Binary Swap
Reduced Binary Swap is a variant of Binary Swap used when the number of processors $N$ is not a power of two [S11]. It uses only $2^{\lfloor \log_2 N \rfloor}$ processors for the main compositing tree, sending images from the remaining $N - 2^{\lfloor \log_2 N \rfloor}$ processors to the active ones in a reduction stage [S11]. This nearly doubles the image blending workload compared to standard Binary Swap for large $N$ and increases latency to $\lceil \log_2 N \rceil + 1$ stages [S11].

## Operating characteristics

**Time and Memory Complexity:**
- **Time Complexity:** The compositing time is $O(N/2 + N/4 + \dots + N/P)$ where $N$ is the number of pixels per processor and $P$ is the number of processors. In the limit as $P \to \infty$, this reduces to $O(N)$ time [S9, unofficial]. This is optimal because the total problem size is $N \times P$ [S9, unofficial].
- **Communication Complexity:** The number of messages is reduced from $N(N-1)$ (direct send) to $N \log_2 N$ [S11].
- **Memory:** Each processor stores a fraction of the final image ($1/P$) during the later stages, but initially stores the full local sub-image [S3, unofficial].

**Measured Performance:**
- On a CM-5 with 512 nodes, compositing a 512x512 vorticity dataset took 0.3310 seconds, with only 0.0097 seconds spent on communication [S3, unofficial].
- On a PVM network with 32 workstations, compositing the same dataset took 4.5180 seconds, with 4.4990 seconds spent on communication, highlighting the sensitivity to network latency [S3, unofficial].
- Speedup for compositing 64x64 images from 32 to 512 nodes was only 1.46 due to overhead [S3, unofficial].

**Strengths and Limitations:**
- **Strengths:** Keeps all processors busy, avoiding the idle-time bottleneck of naive binary compositing [S4, unofficial][S8]. Efficient for massively parallel systems with low-latency networks (e.g., hypercube) [S9, unofficial]. Simple implementation using XOR for partner calculation [S3, unofficial].
- **Limitations:** Requires $N$ to be a power of two for the standard algorithm [S3, unofficial][S11]. Synchronization overhead at each stage [S1]. Performance degrades on high-latency networks (e.g., PVM) compared to rendering time [S3, unofficial]. Load imbalance can occur on heterogeneous networks [S3, unofficial].

**When to Use:**
- Use when $N$ is a power of two and the network has low latency (e.g., dedicated HPC clusters) [S3, S4, unofficial].
- Use when rendering large volumes on many processors where compositing would otherwise be a bottleneck [S3, unofficial].

**When Not to Use:**
- Avoid if $N$ is not a power of two and variants are not implemented [S3, unofficial][S11].
- Avoid on high-latency networks unless optimizations (like BSLC) are used [S3, unofficial].
- Avoid for very small images where overhead dominates [S3, unofficial].

## Background

Binary Swap Compositing was introduced by Li et al. in 1993 as a solution to the compositing bottleneck in massively parallel volume rendering [S2][S3, S4, unofficial][S8]. Prior methods, such as naive binary compositing, left many processors idle as the compositing tree height increased, which was unacceptable for systems with thousands of processors like the CM-5 [S3, S4, unofficial][S8]. The method was developed to ensure every processor participates in all stages of the compositing process by splitting the image plane between pairs [S3, S4, unofficial]. It has been implemented on various platforms including the CM-5 and PVM networks [S3, unofficial]. Variants like 2-3 Swap and Radix-k were later developed to handle non-power-of-two processor counts [S1][S5, unofficial].

## Sources

[S1] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
[S2] A data distributed, parallel algorithm for ray-traced volume rendering, https://doi.org/10.1109/prs.1993.586080, fetched 2026-10-24
[S3] NASA Technical Reports Server (NTRS) 19940009248: A data distributed parallel algorithm for ray-traced volume rendering, https://archive.org/details/NASA_NTRS_Archive_19940009248, fetched 2026-10-26 (unofficial)
[S4] DTIC ADA270501: A Data Distributed Parallel Algorithm for Ray-Traced Volume Rendering, https://archive.org/details/DTIC_ADA270501, fetched 2026-10-26 (unofficial)
[S5] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S6] rishit-AI/parallel-volume-rendering-with-binary-swap, https://github.com/rishit-AI/parallel-volume-rendering-with-binary-swap, fetched 2026-10-27 (unofficial)
[S7] jhadivyanshu24/Parallel-3D-Volume-Rendering-with-MPI-CS677, https://github.com/jhadivyanshu24/Parallel-3D-Volume-Rendering-with-MPI-CS677, fetched 2026-10-27 (unofficial)
[S8] A data distributed, parallel algorithm for ray-traced volume ..., https://www.cs.ucdavis.edu/~ma/papers/PRS93.pdf, fetched 2026-10-27
[S9] Parallel sphere rendering, https://digital.library.unt.edu/ark:/67531/metadc794439/?q=parallel volume rendering, fetched 2026-10-29 (unofficial)
[S10] PDF A Divided-Screenwise Hierarchical Compositing for Sort-Last Parallel ..., http://www-ppl.ist.osaka-u.ac.jp/research/papers/200304_ino_ipdps.pdf, fetched 2026-10-29
[S11] Massively Parallel Volume Rendering Using 2-3 Swap ..., http://vis.cs.ucdavis.edu/papers/SC08_compositing.pdf, fetched 2026-10-29
[S12] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
