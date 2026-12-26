# Parallel Binary-Swap Compositing

Also called: Binary-Swap Compositing Method

## Overview
Parallel Binary-Swap Compositing is a parallel image compositing algorithm designed to combine independently rendered image tiles from multiple processors into a single final image for massively parallel processing environments [S1][S2, unofficial]. It solves the problem of efficiently merging disjoint subimages without global synchronization or atomics by iteratively pairing processors and exchanging half of their current subimages [S2, unofficial]. Unlike approaches where communication dominates or processors idle, this method decreases the image size for sending and compositing at each step, ensuring all processors remain busy with useful work throughout the process [S1].

## How it works
**Inputs and Outputs:**
- **Input:** $P$ processors, each holding a partial subimage of the final frame. The total image size is $A$ pixels (where $A^{1/2} \times A^{1/2}$ is the image dimension) [S2, unofficial]. Each pixel consists of intensity and opacity, represented as 16 bytes [S2, unofficial].
- **Output:** A single composite image on each processor (all processors hold the identical final result) [S2, unofficial].

**Data Structures:**
- **Subimage:** A 2D array of pixels. Initially, each processor holds a subimage of size $A/P$ [G]. The layout operates on contiguous blocks of pixels representing a spatial partition of the final image [S1][S2, unofficial].
- **k-D Tree:** The compositing tree and data distribution are managed using a k-D tree structure [S1]. This structure determines the pairing of processors at each stage [S1].

**Parameters:**
- $P$: Number of processors [S2, unofficial].
- $A$: Total number of pixels in the final image [S2, unofficial].
- $T_o$: Time to composite one pixel using the 'over' operation [S2, unofficial].
- $T_s$: Start-up time per message [S2, unofficial].
- $T_c$: Message transmission time per byte [S2, unofficial].
- Pixel size: 16 bytes (intensity + opacity) [S2, unofficial].

**Steps:**
1. **Initialization:** Each processor $i$ holds a subimage $I_i$ of size $A/P$ [G]. The processors are organized into a binary tree structure (k-D tree) [S1].
2. **Iterative Swapping:** Perform $\log_2 P$ communication steps, indexed by $k = 1$ to $\log_2 P$ [S2, unofficial].
   a. **Pairing:** At stage $k$, processors are paired based on the k-D tree structure [S1]. Each pair consists of two processors, denoted as $PE$ and $PE'$ [S2, unofficial].
   b. **Exchange:** One processor in the pair sends half of its current subimage to the other processor, and receives the other half in return [S2, unofficial]. The size of the exchanged subimage at stage $k$ is $A/2^k$ [S2, unofficial].
   c. **Compositing:** Each processor composites the received half-subimage with the half-subimage it kept using the standard 'over' operator [S2, unofficial].
   d. **Update:** Replace the current subimage with the composited result [S2, unofficial]. The subimage size doubles each step, reaching $A$ after $\log_2 P$ steps [S2, unofficial].
3. **Termination:** After $\log_2 P$ steps, each processor holds the full composite image of size $A$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_binary_swap_compositing(subimage, processor_id, num_processors, A):
    """
    Performs parallel binary-swap compositing.
    
    Args:
        subimage: 2D array of pixels (intensity, opacity) held by this processor.
                  Initial size is A / num_processors.
        processor_id: Unique ID of this processor (0 to num_processors - 1).
        num_processors: Total number of processors P.
        A: Total number of pixels in the final image.
    
    Returns:
        The fully composited image (size A).
    """
    import math
    
    num_stages = int(math.log2(num_processors))
    
    # Iterate through each stage of the binary swap
    for k in range(1, num_stages + 1):
        # Determine the partner processor for this stage using bit manipulation
        partner_id = processor_id ^ (1 << (k - 1))
        
        # Calculate the size of the subimage to exchange at stage k
        exchange_size_pixels = A // (2 ** k)
        
        # Split current subimage into two halves
        half_size = len(subimage) // 2
        half1 = subimage[:half_size]
        half2 = subimage[half_size:]
        
        # Determine which half to send and which to keep based on processor ID
        # Ensures that the "kept" part and "received" part are adjacent in the final image
        if processor_id < partner_id:
            send_half = half2
            keep_half = half1
        else:
            send_half = half1
            keep_half = half2
            
        # Blocking send/recv exchange with partner
        # The sources do not specify the exact communication primitive; 
        # in practice, this uses a standard point-to-point call (e.g., MPI_Sendrecv)
        received_half = None  # Standard blocking exchange with partner_id
        
        # Composite: Over operation
        new_subimage = []
        for p1, p2 in zip(keep_half, received_half):
            # Standard Porter-Duff 'over' compositing [S2, unofficial]
            c1, a1 = p1
            c2, a2 = p2
            a_new = a1 + a2 * (1.0 - a1)
            c_new = c1 + c2 * (1.0 - a1)
            new_subimage.append((c_new, a_new))
            
        subimage = new_subimage
        
    return subimage
```

**Edge Cases and Pitfalls:**
- **Split Direction:** The sources do not specify whether the subimage is split along rows or columns; any consistent spatial partition works [G].
- **Synchronization:** Although the method is lock-free, it requires synchronization between paired processors at each stage (send/receive must complete before compositing) [S2, unofficial].

## Subtopics

### [2-3 Swap Compositing](12223-2-3-swap-compositing.md)
Allows an arbitrary number of processors $N$ (not just powers of two) while maintaining $O(N \log N)$ complexity. Choose when $N$ is not a power of two.

### [Binary-Swap with Bounding Rectangle (BSBR) Method](24197-binary-swap-with-bounding-rectangle-bsbr-method.md)
Reduces communication by only exchanging pixels within the bounding rectangle of non-blank pixels. Choose when data is sparse and bounding rectangles are small.

### [Binary-Swap with Bounding Rectangle and Run-Length Encoding (BSBRC)](24195-binary-swap-with-bounding-rectangle-and-run-length-encoding-.md)
Further optimizes BSBR by using run-length encoding to avoid sending blank pixels. Choose when data is highly sparse.

## Operating characteristics
**Time and Memory Complexity:**
- **Communication Steps:** $\log_2 P$ steps [S2, unofficial].
- **Local Computation Time:** $T_{comp}(BS) = \sum_{k=1}^{\log P} \left( T_o \times \frac{A}{2^k} \right)$ [S2, unofficial]. This simplifies to $T_o \times A \times (1 - 1/P)$, which is $O(A)$ [S2, unofficial].
- **Communication Time:** $T_{comm}(BS) = \sum_{k=1}^{\log P} \left( T_s + \left( 16 \cdot \frac{A}{2^k} \right) \times T_c \right)$ [S2, unofficial]. This simplifies to $\log_2 P \times T_s + 16 \times A \times (1 - 1/P) \times T_c$, which is $O(A + T_s \log P)$ [S2, unofficial].
- **Total Pixels Transmitted per Processor:** $P \times \sum_{k=1}^{\log P} A/2^k$ [S2, unofficial].

**Measured Performance:**
- The method was tested on a network of 32 heterogeneous workstations (IBM RS/6000-550, HP9000/730, Sun Sparc-10/30) and a CM-5 [S1].
- Specific performance numbers (e.g., speedup, wall-clock time) are not provided in the sources, but the method is described as "very efficient" due to decreasing image size and full processor utilization [S1].

**Strengths and Limitations:**
- **Strengths:**
  - Keeps all processors busy with useful work [S1].
  - Simple to implement using a k-D tree structure [S1].
  - Efficient communication as the data size decreases at each step [S1].
  - No atomics or locks required [S1].
- **Limitations:**
  - Communication overhead can dominate if $T_s$ is large relative to $T_c \times A$ [S2, unofficial].

**When to Use:**
- Use when simple implementation and full processor utilization are priorities [S1].

**When Not to Use:**
- Use [2-3 Swap Compositing](12223-2-3-swap-compositing.md) if $P$ is not a power of two [G].
- Use [BSBR](24197-binary-swap-with-bounding-rectangle-bsbr-method.md) or [BSBRC](24195-binary-swap-with-bounding-rectangle-and-run-length-encoding-.md) if data is sparse [G].

## Background
Parallel Binary-Swap Compositing was originally proposed for parallel volume rendering to composite ray-traced subimages to a full image [S2, unofficial]. It was developed as part of a data-distributed, parallel algorithm for ray-traced volume rendering [S1]. The method is particularly suitable for massively parallel processing systems due to its efficiency and simplicity [S1]. It has been implemented on the CM-5 and networks of scientific workstations [S1].

## Sources
[S1] A data distributed, parallel algorithm for ray-traced volume ..., https://www.cs.ucdavis.edu/~ma/papers/PRS93.pdf, fetched 2026-10-27
[S2] PDF Ef cient Compositing Methods for the Sort-Last-Sparse Parallel Volume ..., https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
