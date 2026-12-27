# Overlapped Visapult Back End

Also called: Overlapped Visapult Back End Implementation, Visapult Back End with Overlapped Data Loading and Rendering

## Overview
The Overlapped Visapult Back End is a method for overlapping volume data loading and rendering within a single distributed processing element (PE) to hide I/O latency [S1]. It solves the problem of network-I/O bottlenecks in remote visualization by decoupling the data transfer phase from the rendering phase using a detached reader thread and SystemV shared memory semaphores [S1]. It differs from pure MPI-only implementations by avoiding the transmission of large scientific data blocks between separate MPI processes, instead relying on shared memory within a single node, though this introduces potential CPU contention on single-CPU nodes [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A time-varying volume dataset distributed across MPI PEs [S1].
- **Output:** Rendered images transmitted to the Visapult viewer [S1].

**Data Structures:**
1. **Shared Memory Block:** A memory region shared between the reader thread and the render process [S1]. Size is twice that of a single time step's worth of data [S1]. Layout is double-buffered: one half is used by the reader thread for writing, the other half by the render process for reading [S1]. Access control is implicit via even-odd decomposition based on the time step index [S1].
2. **Control Variables:** Stored in shared memory, indicating the requested action (read specific time step or exit) [S1].
3. **Semaphores:** Two SystemV shared memory semaphores, `sem_A` and `sem_B` [S1]. `sem_A` acts as a barrier for the reader thread [S1]. `sem_B` acts as a barrier for the render process [S1].

**Numbered Steps:**
1. **Initialization:** Each MPI PE creates a pair of SystemV shared memory semaphores (`sem_A`, `sem_B`) and the shared memory block [S1]. `sem_A` is initialized to allow the reader thread to proceed first, and `sem_B` starts closed to enforce ordering [G].
2. **Thread Launch:** The MPI process (render process) launches a detached pthread (reader thread) [S1].
3. **Reader Thread Loop:** The reader thread blocks waiting for `sem_A` [S1]. Upon gaining access, it reads the control variable from shared memory [S1]. If the control variable requests data for time step $t$, the reader thread loads the data for time step $t$ into the appropriate half of the shared memory block (determined by $t \pmod 2$) [S1]. If the control variable requests termination, the reader thread exits [S1]. After completing the activity, the reader thread posts to `sem_B` and blocks waiting for `sem_A` again [S1].
4. **Render Process Loop:** The render process requests data for time step 0 [S1]. Once loaded, it requests data for time step 1 and begins rendering time step 0 [S1]. Upon rendering completion, results are transmitted to the viewer [S1]. The render process then blocks while attempting to gain access to semaphore B [S1]. Upon gaining access to semaphore B, the render process requests the next time step's worth of data and posts to semaphore A, continuing until all data is processed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading

def overlapped_visapult_backend(time_step_size, num_time_steps):
    # Shared state initialization
    shared_mem = bytearray(2 * time_step_size)
    sem_A = threading.Semaphore(1)  # Reader barrier, initialized to allow reader to proceed first [G]
    sem_B = threading.Semaphore(0)  # Render barrier, initialized to block render initially [G]
    control_var = {'action': 'READ', 'time_step': 0}

    def reader_thread():
        while True:
            sem_A.acquire()  # Block waiting to gain access to semaphore A
            action = control_var['action']
            t = control_var['time_step']
            if action == 'EXIT':
                break
            buffer_idx = t % 2
            buffer_start = buffer_idx * time_step_size
            # Load data for time step t into shared_mem[buffer_start : buffer_start + time_step_size]
            # (Standard I/O operation; implementation details not given in the sources.)
            sem_B.release()  # Post to semaphore B
            # Block awaiting access to semaphore A again
            sem_A.acquire()

    def render_process():
        # Request data for time step zero
        control_var['action'] = 'READ'
        control_var['time_step'] = 0
        sem_A.release()  # Wake reader thread

        t = 0
        while True:
            sem_B.acquire()  # Block while attempting to gain access to semaphore B
            # Request next time step immediately after load, before rendering
            t += 1
            if t >= num_time_steps:
                control_var['action'] = 'EXIT'
                sem_A.release()  # Wake reader to exit
                break
            control_var['time_step'] = t
            sem_A.release()  # Request next time step

            # Render and transmit current time step
            buffer_idx = t - 1
            buffer_start = buffer_idx * time_step_size
            # Render volume data from shared_mem[buffer_start : buffer_start + time_step_size]
            # (Standard rendering operation)
            # Transmit results to viewer
            # (Standard network operation)

    # Launch detached reader thread
    reader = threading.Thread(target=reader_thread, daemon=True)
    reader.start()
    render_process()
```

**Edge Cases and Pitfalls:**
- **CPU Contention:** On distributed memory systems with single-CPU nodes, the reader thread and render process share a single CPU, leading to contention [S1].
- **Synchronization Errors:** Incorrect initialization of semaphores can lead to deadlocks; the reader must block on `sem_A` initially, and the render process must block on `sem_B` initially to ensure the reader loads data before the render process attempts to read it [G].
- **Buffer Overwrite:** The even-odd decomposition guarantees that the reader and render process do not access the same buffer simultaneously [S1]. The strict pipeline synchronization ensures no overwrite occurs during rendering [S1].

## Operating characteristics
- **Time Complexity:** The method overlaps I/O and computation; total time is approximately $\max(\sum \text{I/O}_t, \sum \text{Render}_t + \sum \text{Transmit}_t)$ [G].
- **Memory Complexity:** $O(S)$ per PE, where $S$ is the size of one time step; the shared memory block is $2S$ [S1].
- **Performance:** On SMP systems with sufficient CPUs, CPU contention is minimized and performance improves by hiding I/O latency [S1]. On single-CPU nodes, contention may reduce performance gains [S1].
- **Strengths:** Avoids large data transfers between MPI processes, reducing network overhead; uses simple SystemV semaphore synchronization [S1].
- **Limitations:** Tied to shared-memory threading (pthreads) within an MPI process; not suitable for pure distributed memory nodes without shared memory support; CPU contention on single-core nodes [S1].

## Background
The method was developed as part of the Visapult project, a distributed, parallel volume rendering application designed for interactive visualization of massive datasets over Wide Area Networks (WAN) [S1]. It was described in a paper detailing the use of detached reader threads, MPI, and shared memory semaphores to enable remote and distributed visualization [S1].

## Sources
[S1] Using High-Speed WANs and Network Data Caches to Enable Remote and Distributed Visualization, https://doi.org/10.5555/370049.370397, fetched 2026-10-26
