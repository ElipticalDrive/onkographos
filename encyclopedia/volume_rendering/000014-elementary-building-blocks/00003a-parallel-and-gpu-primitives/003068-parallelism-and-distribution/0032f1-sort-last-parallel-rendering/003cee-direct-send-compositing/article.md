# Direct Send Compositing

## Overview
Direct Send Compositing is the simplest parallel image compositing technique for sort-last volume rendering, where each processor sends its partial image pixel data directly to the specific processor responsible for compositing that image partition [S3]. It solves the problem of aggregating depth-sorted raycasting fragments from multiple processors into a final image by utilizing a single stage of all-to-all communication [S3]. It distinguishes itself from its siblings, such as [Binary Swap](6889-sort-last-parallel-rendering.md) and [SLIC Parallel Image Compositing](10848-slic-parallel-image-compositing.md), by avoiding hierarchical or view-dependent scheduling in favor of a flat, one-step exchange, making it conceptually straightforward but prone to link contention and MPI buffer limits at scale [S1][S3].

## How it works
**Inputs and Outputs:**
- **Input:** Partial images rendered by $N$ processors. Each processor $i$ holds a full-resolution image of size $P$ pixels (where $P$ is the total number of pixels in the final image, e.g., $W \times H$) [S3].
- **Output:** The final composited image, assembled from $N$ tiles, each composited by a dedicated processor [S2, unofficial].

**Data Structures:**
- **Image Tile:** A rectangular region of the final image [G]. In Direct Send, the image is divided into $N$ tiles, one per processor [S1].
- **Pixel Data:** Each pixel typically contains color (RGBA) and depth information [G].
- **Communication Buffer:** A buffer large enough to hold the exchanged pixel data for each processor [G].

**Numbered Steps:**
1. **Partition Assignment:** The final image is divided into $N$ screen-space tiles [S1]. Processor $i$ is assigned the responsibility of compositing tile $i$ [G].
2. **Fragment Exchange (All-to-All):**
   - Each processor $i$ identifies the $N-1$ other tiles it needs to composite its own tile $i$ [G].
   - Processor $i$ sends its entire rendered image to all other $N-1$ processors [S3].
   - Processor $i$ receives the corresponding tiles from all other $N-1$ processors [S3].
   - This constitutes a single stage of all-to-all communication [S3].
3. **Local Compositing:**
   - Once all required tiles have arrived, processor $i$ composites its assigned tile $i$ independently [S2, unofficial].
   - Compositing orders the received raycasting fragments in the correct depth order [S1].
4. **Final Gathering:**
   - Each processor sends its composited tile to a designated master process (or all processors) to assemble the final image [S2, unofficial].

**Formulas:**
Let $N$ be the number of processors and $P$ be the total number of pixels in the final image [S3].
- **Number of messages sent/received per processor:**
  $$N_{sendrecv} = N - 1$$
  Each processor sends to and receives from $N-1$ other processors [S3].
- **Total pixel data sent/received per processor:**
  $$P_{sendrecv} = P \times \left(1 - \frac{1}{N}\right)$$
  This represents the total volume of pixel data exchanged per processor in the worst case (sending full images) [S3].
- **Compositing Time ($T_{comp}$):**
  $$T_{comp} = T_{exchange} + T_{blend}$$
  Where $T_{exchange}$ is the time for sending and receiving, and $T_{blend}$ is the time for blending [S3].
  Assuming full-duplex communication and equal latency $l_{sendrecv}$ for send/receive:
  $$T_{exchange} = \max(L_{send} + T_{send}, L_{recv} + T_{recv})$$
  $$L_{send} = N_{send} \times l_{sendrecv}, \quad T_{send} = \frac{P_{send}}{B_{sendrecv}}$$
  $$L_{recv} = N_{recv} \times l_{sendrecv}, \quad T_{recv} = \frac{P_{recv}}{B_{sendrecv}}$$
  $$T_{blend} = \frac{P_{blend}}{B_{blend}}$$
  For Direct Send, $S=1$ (one stage), so:
  $$N_{sendrecv} = N - 1$$
  $$P_{sendrecv} = P \times \left(1 - \frac{1}{N}\right)$$
  $$P_{blend} = P$$
  $$T_{comp} \le l_{sendrecv} \times (N - 1) + \frac{P \times (1 - 1/N)}{B_{sendrecv}} + \frac{P}{B_{blend}}$$
  [S3]

**Parameters:**
- **Communication Steps:** 1 [S2, unofficial].
- **Synchronization Points:** 2 (one after exchange, one after gathering) [S2, unofficial].
- **Typical Values:** $N$ is the number of processors. $P$ is $W \times H$. $B_{sendrecv}$ is network bandwidth. $B_{blend}$ is CPU/GPU compositing speed [G].

**Edge Cases and Pitfalls:**
- **Link Contention:** Multiple processors may send messages to the same processor simultaneously, causing network congestion [S3].
- **MPI Buffer Limits:** On machines like Cray XT4, large data sizes and all-to-all communication can exceed MPI capabilities. For $4096^2$ images, failures occurred beyond 1021 processors due to buffer limits [S3].
- **Message Size Thresholds:** Timing drops occur when message size exceeds `MPICH_MAX_SHORT_MSG_SIZE` (default 128,000 bytes), switching from short (eager) to long message protocols [S3].
- **Worst-Case Messages:** In the worst case, $N(N-1)$ messages are exchanged among $N$ processors [S3].
- **Optimization:** The algorithm can be tuned to send only pixels that need compositing (e.g., transparent pixels), reducing the number of exchanging nodes to an average of $N$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def direct_send_compositing(processor_id, N, P, image_buffer, bandwidth_send, bandwidth_blend, latency_sendrecv):
    # Inputs: processor_id (int), N (int), P (int), image_buffer (list of pixels),
    # bandwidth_send (float), bandwidth_blend (float), latency_sendrecv (float)
    # Outputs: composited_tile (list of pixels)

    # 1. Partition Assignment: Each processor handles tile_id = processor_id
    tile_id = processor_id
    pixels_per_tile = P // N

    # 2. Fragment Exchange (All-to-All)
    # Each processor sends its full image to all other N-1 processors
    # and receives N-1 tiles from them.
    # In MPI, this is typically MPI_Alltoallv.
    tiles_received = []
    for peer in range(N):
        if peer != processor_id:
            # Send full image to peer
            send_data = image_buffer
            send_size = len(send_data)
            send_time = latency_sendrecv + send_size / bandwidth_send

            # Receive tile from peer
            # [G] Standard MPI receive or socket read for pixels_per_tile pixels
            recv_data = receive_tile_from(peer, pixels_per_tile)
            recv_size = len(recv_data)
            recv_time = latency_sendrecv + recv_size / bandwidth_send

            # Overlap send/receive if full-duplex
            exchange_time = max(send_time, recv_time)
            tiles_received.append(recv_data)

    # 3. Local Compositing
    # Combine received tiles with local tile in depth order
    local_tile = image_buffer[tile_id * pixels_per_tile : (tile_id + 1) * pixels_per_tile]
    composited_tile = local_tile
    for tile in tiles_received:
        # [G] Standard volume compositing (over operator)
        composited_tile = composite_over(composited_tile, tile)

    # 4. Final Gathering
    # Send composited_tile to master or all processors
    # [G] Standard MPI scatter/gather or broadcast
    send_composited_tile(composited_tile)

    return composited_tile
```

## Subtopics

### [SLIC Parallel Image Compositing](10848-slic-parallel-image-compositing.md)
SLIC (Sort-Last Image Compositing) is an optimized parallel image compositing algorithm for sort-last rendering that minimizes the number of messages exchanged among processors using a view-dependent precomputed compositing schedule. It distinguishes itself from standard Direct Send compositing by minimizing total data volume through this schedule, making it particularly effective for high-resolution images where communication overhead is significant. Choose it when network bandwidth is constrained and view-dependent sparsity is high.

### [Tiling Compositing](12057-tiling-compositing.md)
Tiling Compositing is a parallel compositing strategy for distributed volume rendering where processing elements (PEs) hold tiles of the final image and pass partial results to adjacent PEs in a staggered, linear fashion to merge them into the final image. Unlike the inverted binary tree method, which leaves a majority of PEs idle during latter cycles, tiling keeps all PEs working on the problem until the final image is completed. Choose it when linear mesh topologies are available and sustained compute utilization is prioritized over minimal latency.

### [Parallel Compositing](16580-parallel-compositing.md)
Parallel Compositing is a distributed rendering method that partitions the final image pixels across multiple tasks, exchanges raycasting fragments to the task owning each pixel's region, performs final compositing using the 'over' operator, and gathers the result on a root task. It differs from [Direct Send Compositing](9377-direct-send-compositing.md) by utilizing `MPI_Alltoallv` for bulk fragment exchange rather than direct sends, and from [SLIC Parallel Image Compositing](10848-slic-parallel-image-compositing.md) by relying on a global all-to-all communication pattern rather than spatial locality-based slicing. Choose it when fragment-level sparsity is high and bulk collective operations are more efficient than per-tile routing.

### [Sequential Image Composition with Bounding Box and Chunking](20817-sequential-image-composition-with-bounding-box-and-chunking.md)
A communication scheme for image composition where a compositing processor receives each processor's local image one at a time, using bounding boxes and chunking to prevent communication buffer overflow. It serializes reception to guarantee messages never exceed the fixed compile-time buffer size, contrasting with methods that assume full-image transmission is feasible. Choose it when hardware has strict fixed-size buffer constraints and serialization overhead is acceptable.

## Operating characteristics
- **Time Complexity:** The communication time scales linearly with the number of processors $N$ due to the all-to-all pattern ($N-1$ sends/receives) [S3].
- **Memory Complexity:** Each processor must store the full image buffer for sending and receiving, plus buffers for the tiles it composites [G].
- **Measured Performance:** On a Cray XT4 machine, Direct Send failed beyond 1021 processors for $4096^2$ images due to MPI buffer limits [S3]. It scales poorly compared to Binary Swap or 2-3 Swap for large $N$ due to link contention and message size thresholds [S3].
- **Scaling:** Scales well for small $N$ but degrades significantly as $N$ increases due to network congestion and MPI limitations [S3].
- **Strengths:** Simplest implementation; only one communication stage; low synchronization overhead [S2, unofficial].
- **Limitations:** High communication volume; link contention; MPI buffer limits; poor scalability for large $N$ and high resolutions [S3].
- **When to Use:** Small-scale clusters; low-resolution images; when implementation simplicity is prioritized over performance [G].
- **When Not to Use:** Large-scale clusters; high-resolution images; when network bandwidth is a bottleneck [G].

## Background
Direct Send Compositing is the simplest image compositing technique for sort-last parallel rendering [S3]. It has been used often in prior work [S1]. It is often compared to Binary Swap, which requires the number of processors to be a power of two and uses a hierarchical communication scheme [S1]. A modified version, 2-3 Swap, was implemented by Yu et al. to overcome the power-of-two limitation of Binary Swap [S1]. Peterka et al. proposed Radix-k, which combines the flexibility of Direct Send and the performance of Binary Swap [S1].

## Sources
[S1] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
[S2] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S3] Massively Parallel Volume Rendering Using 2-3 Swap ..., http://vis.cs.ucdavis.edu/papers/SC08_compositing.pdf, fetched 2026-10-29
