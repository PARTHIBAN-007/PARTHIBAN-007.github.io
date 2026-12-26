---
title: Pipeline Parallelism
description: Pipeline Parallelism(G Pipe, 1F1B, Zero Bubble)
category: 5D Parallelism
date: 2026-12-21
---
[Data Parallelism](https://parthiban-007.github.io/blog/5d-parallelism/data-parallelism/) blog explains how data is distributed across multiple GPUs and how each approach increase the efficiency of the system by having a tradeoff among Memory, Compute and Communications. Let's explore how model is distributed across GPUs and how pipeline parallelism distributes the model across GPUs.

> Blog series on 5D Parallelism is written based on the [Hugging Face Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

As LLMs grow from billions to trillions of parameters, a single GPU can't store all of them. The model has to be distributed across GPUs. Pipeline Parallelism distributes the model across GPUs by dividing it into groups of layers and processing each group sequentially. Since LLMs have sequential Transformer blocks, those blocks are distributed across GPUs.

Let's consider a model with 8 layers that is distributed across 4 GPUs.

> Pipeline Parallelism with 4 GPUs is denoted as PP=4. The number of GPUs in the system is defined as the world size (while rank is each individual GPU's ID, usually starting from 0), so in a 4-GPU system, the world size is 4.

The 8 layers can be distributed across 4 GPUs, where each GPU processes 2 layers.

Since an LLM's Transformer blocks are sequential, each GPU doesn't perform work independently. Let's look at the diagram, where GPU 1 performs the processing for layers 1 and 2 and then sends the activations to GPU 2; until then, GPU 2 sits idle and doesn't perform any work. GPU 2 performs the processing for layers 3 and 4 and shares the activations with GPU 3, which then processes layers 5 and 6 and gives the activations to GPU 4, which processes layers 7 and 8.

After performing the forward pass for all the layers, GPU 4 (which holds the final layers) computes the loss, and the backward pass now has to be performed. Since the backward pass always starts from the last layers, the same GPU performs the backward pass for layers 8 and 7 and then shares the gradients with GPU 3, which then performs the gradient calculation for layers 6 and 5 and shares the gradients with GPU 2, which then performs the gradient calculation for layers 4 and 3 and shares the gradients with GPU 1, which then calculates the gradients for layers 2 and 1.

![](Pasted%20image%2020261220164542.png)
Now, both the forward and backward passes are completed.

The naive pipeline parallelism approach of distributing a model across GPUs into groups of layers, since a single GPU can't store all the parameters of the model, satisfies the memory aspect, but the other core aspect of the parallelism approach is compute, which is underutilized.

LLMs have sequential Transformer blocks. The word "sequential" is contrary to the parallelism approach. Parallelism is built on the principle of processing work simultaneously (ideally independently). As shown in the diagram, there is a lot of time when a GPU is idle and doesn't perform any operations. There is more time when a GPU doesn't perform any operations than when it is performing operations, which again confirms that the compute is underutilized, and the time slots where a GPU is idle are typically referred to as **bubbles**. Naive pipeline parallelism has a large bubble. Let's look at other pipeline parallelism techniques to see how the bubble is reduced and how the compute is utilized effectively.
### GPipe (AFAB)
Instead of processing a whole batch, the GPipe (All-Forward, All-Backward) mechanism processes micro-batches. Each batch is split into multiple micro-batches. When GPU 1 is performing the forward pass for micro-batch 2, GPU 2 can process the forward pass for micro-batch 1. So it makes sure that the GPUs are utilized better than when processing a whole batch.

![](Pasted%20image%2020261221195509.png)

>In this diagram, the numbers 1, 2, 3, ... represent the micro-batches, whereas the previous diagram represented each layer (so in the backward pass, the layers were processed in reverse order). In this diagram, since the numbers represent batches, the notation is not reversed—though within each micro-batch, the layers are still processed backwards. All the following diagrams represent micro-batches, not layers.

The time $T$ notation in the diagram is not based on any scale; it is used to show how each approach reduces the total execution time and is for representation purposes only.

Importantly, each forward pass for a micro-batch is represented as $1t$, while the backward pass for a micro-batch is represented as $2t$, as you can see from the size difference in the representation.

$$Y = XW$$

In the forward pass, there is a matrix multiplication between the input and the weights. In the backward pass, however, there are two calculations—finding the gradient with respect to the input activations ($X$) and finding the gradient with respect to the weights ($W$)—where each involves one matrix multiplication:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top, \qquad \frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$$

(where $L$ is the loss and $\frac{\partial L}{\partial Y}$ is the incoming gradient from the next layer). So there are two matrix multiplication operations in the backward pass, while the forward pass performs only one matrix multiplication. For this example, it is one matrix multiplication in the forward pass and two matrix multiplications in the backward pass, though that is not always the case—a forward pass can have $n$ matrix multiplications and other binary and unary operations. Still, it is generally considered that the backward pass takes roughly 2x the time of the forward pass, so the backward pass is represented as $2t$ and the forward pass is represented as $1t$.

Even though it processes batches as micro-batches, activation memory is still a bottleneck. Consider GPU 1: until it performs the backward pass for micro-batch 1, it still has to store those activations. GPU 1 is not only storing activations for micro-batch 1—it also needs to store them for all the other micro-batches until their respective backward passes are performed to free the activations.

Scheduling mechanism in PipeDream is a simpler approach where the GPU 1 process the micro batch from the data loader and pass the activations to the GPU 2 and load the next micro batch from the data loader and process it where GPU 2 process the request from the activations from the GPU 1 and pass it to the next GPU. Where the GPU 4 has the last layers which process the micro batches. after processing it is aware that all the layers are processed for forward pass then it calculates the loss and starts the backward pass for first micro batch the batch and pass the gradients to the GPU(r+1).  In the meantime GPU 1 processed all the micro batches for the batch and sit idle till there is a request for backward pass to free the gradients.

Still, there is a significant bubble (GPU idle time) and high activation memory consumption.

### PipeDream (1F1B)
PipeDream (1 Forward 1 Backward) interleaves forward and backward passes across micro-batches instead of running all forward passes first and all backward passes afterward. Because each earlier micro-batch finishes its backward pass much sooner, the activation memory consumption is reduced significantly.
![](Pasted%20image%2020261226105401.png)

Before getting into the scheduling mechanism of 1F1B, let me explain the phases of processing. In a processing step, there are 3 phases:
 - Warmup State  
 - Steady State  
 - Cooldown State

The warmup stage is the initial stage where each GPU is capped at a maximum number of forward passes, and the warmup stage ends when its backward pass starts. Once a GPU reaches this limit, even though the backward pass has started on GPU 4, that GPU doesn't perform another forward pass until it receives and completes a backward pass. Performing a backward pass is important because without it, the activation memory for that micro-batch stays stored, which increases memory usage. So it shouldn't perform another forward pass until it performs a backward pass. With respect to 1F1B, the warmup rule is $(p - r)$, where $p$ is the pipeline parallel size (number of GPUs/stages) and $r$ is the rank (0-indexed ID) of the GPU.

Here is the number of forward passes for each GPU:

GPU 1 - 4 (4 - 0)  
GPU 2 - 3 (4 - 1)   
GPU 3 - 2 (4 - 2)   
GPU 4 - 1 (4 - 3)  

The steady state is the next state; it starts when the backward pass is initiated for a micro-batch. It is a state where there is a mix of forward and backward passes, and in 1F1B, a backward pass is preferred whenever there is both a forward request for micro-batch $n$ and a backward request for micro-batch $m$ (alternating one forward and one backward pass).

Even though the steady state has started on GPU 4 at $t = 5$, GPUs 1, 2, and 3 can't perform another forward pass yet because they haven't received and completed a backward pass, so they sit idle.

The cooldown state is the final state, where each GPU only processes backward passes. When all the micro-batches have completed their forward pass and only backward passes remain for some or all micro-batches, it only processes those requests and completes the processing across layers once all the micro-batches are processed.

Let's look at some timeslots $t$ to understand how the actual scheduling works (anything sent at the end of a timeslot is received in the next timeslot):

**t = 1:**
- GPU 1: Runs the forward pass for micro-batch 1 from the dataloader and sends activations to GPU 2.
- GPU 2: Idle (no activations received).
- GPU 3: Idle (no activations received).
- GPU 4: Idle (no activations received).

**t = 2:**
- GPU 1: Runs the forward pass for micro-batch 2 from the dataloader and sends activations to GPU 2.
- GPU 2: Runs the forward pass for micro-batch 1 (activations received from GPU 1) and sends activations to GPU 3.
- GPU 3: Idle (no activations received).
- GPU 4: Idle (no activations received).

**t = 3:**
- GPU 1: Runs the forward pass for micro-batch 3 from the dataloader and sends activations to GPU 2.
- GPU 2: Runs the forward pass for micro-batch 2 (activations received from GPU 1) and sends activations to GPU 3.
- GPU 3: Runs the forward pass for micro-batch 1 (activations received from GPU 2) and sends activations to GPU 4.
- GPU 4: Idle (no activations received).

**t = 4:**
- GPU 1: Runs the forward pass for micro-batch 4 from the dataloader and sends activations to GPU 2.
- GPU 2: Runs the forward pass for micro-batch 3 (activations received from GPU 1) and sends activations to GPU 3.
- GPU 3: Runs the forward pass for micro-batch 2 (activations received from GPU 2) and sends activations to GPU 4.
- GPU 4: Runs the forward pass for micro-batch 1 (activations received from GPU 3), calculates the loss, and prepares the backward pass.

**t = 5:**
- GPU 1: Sits idle. Capped by the warmup rule (all 4 warmup forward passes completed).
- GPU 2: Sits idle. Capped by the warmup rule (all 3 warmup forward passes completed).
- GPU 3: Sits idle. Capped by the warmup rule (all 2 warmup forward passes completed).
- GPU 4: Starts the backward pass for micro-batch 1 (takes $2t$).

**t = 6:**
- GPU 1: Sits idle. Capped by the warmup rule.
- GPU 2: Sits idle. Capped by the warmup rule.
- GPU 3: Sits idle. Capped by the warmup rule.
- GPU 4: Completes the backward pass for micro-batch 1, frees its activations, and sends the activation gradients to GPU 3.

**t = 7:**
- GPU 1: Sits idle. Capped by the warmup rule.
- GPU 2: Sits idle. Capped by the warmup rule.
- GPU 3: Starts the backward pass for micro-batch 1 (activation gradients received from GPU 4) and enters the steady state. Once this backward pass finishes, it frees the activations for micro-batch 1—opening a slot to run another forward pass without exceeding its cap of 2 in-flight micro-batches.
- GPU 4: Runs the forward pass for micro-batch 2 (activations received from GPU 3) and calculates the loss.

**t = 8:**
- GPU 1: Sits idle. Capped by the warmup rule.
- GPU 2: Sits idle. Capped by the warmup rule.
- GPU 3: Completes the backward pass for micro-batch 1, frees its activations, and sends the activation gradients to GPU 2.
- GPU 4: Starts the backward pass for micro-batch 2.

**t = 9:**
- GPU 1: Sits idle. Capped by the warmup rule.
- GPU 2: Starts the backward pass for micro-batch 1 (activation gradients received from GPU 3) and enters the steady state.
- GPU 3: Runs the forward pass for micro-batch 3 (activations received from GPU 2) and sends activations to GPU 4.
- GPU 4: Completes the backward pass for micro-batch 2, frees its activations, and sends the activation gradients to GPU 3.

**t = 10:**
- GPU 1: Sits idle. Capped by the warmup rule.
- GPU 2: Completes the backward pass for micro-batch 1, frees its activations, and sends the activation gradients to GPU 1.
- GPU 3: Starts the backward pass for micro-batch 2 (activation gradients received from GPU 4).
- GPU 4: Runs the forward pass for micro-batch 3 (activations received from GPU 3) and calculates the loss.

**t = 11:**
- GPU 1: Starts the backward pass for micro-batch 1 (activation gradients received from GPU 2) and enters the steady state.
- GPU 2: Runs the forward pass for micro-batch 4 (activations received from GPU 1) and sends activations to GPU 3.
- GPU 3: Completes the backward pass for micro-batch 2, frees its activations, and sends the activation gradients to GPU 2.
- GPU 4: Starts the backward pass for micro-batch 3.

**t = 12:**
- GPU 1: Completes the backward pass for micro-batch 1 and frees its activations (no earlier GPU to send activation gradients to).
- GPU 2: Starts the backward pass for micro-batch 2 (activation gradients received from GPU 3).
- GPU 3: Runs the forward pass for micro-batch 4 (activations received from GPU 2) and sends activations to GPU 4.
- GPU 4: Completes the backward pass for micro-batch 3, frees its activations, and sends the activation gradients to GPU 3.

**t = 13:**
- GPU 1: Runs the forward pass for micro-batch 5 from the dataloader and sends activations to GPU 2.
- GPU 2: Completes the backward pass for micro-batch 2, frees its activations, and sends the activation gradients to GPU 1.
- GPU 3: Starts the backward pass for micro-batch 3 (activation gradients received from GPU 4).
- GPU 4: Runs the forward pass for micro-batch 4 (activations received from GPU 3) and calculates the loss.

Now all the GPUs in the system have entered the steady state, where they alternate between forward and backward passes. Later, when there are no forward passes left to run, each GPU enters the cooldown state and finishes its remaining backward passes—freeing the stored activations and completing processing for all micro-batches.

The scheduling mechanism is designed so that each GPU can either receive activations for a forward pass from rank $r - 1$ (or from the dataloader for rank 0 / GPU 1) or receive activation gradients for a backward pass from rank $r + 1$ (while the last GPU computes the loss itself to start the backward pass). It gives preference to the backward pass over the forward pass. So even if pending forward passes are waiting (held back by the warmup cap), whenever activation gradients arrive for a backward pass, the backward pass is processed first. That makes sense here because running the backward pass frees stored activations, though other approaches don't always prioritize it the same way—let's look at those in detail in the next section. Just keep in mind that PipeDream (1F1B) prioritizes a backward pass over a forward pass.


> 1F1B diagrams are sometimes shown using two scheduling styles (loosely called "memory-bound" and "compute-bound" representations). The diagram above follows the strict memory-capped approach using the warmup rule, whereas the following diagram uses a relaxed approach that doesn't strictly follow the warmup rule and processes extra micro-batches earlier (which doesn't change the total execution time here, though it holds more activations in memory). Online, there is a mix of strict and relaxed scheduling representations across NVIDIA blogs, research papers, and Zero Bubble articles. So I have added the second schedule as well—don't get confused by the different schedules, like I did.![](Pasted%20image%2020261221195528.png)

Even though 1F1B reduces activation memory significantly, the total execution time is still the same as AFAB—the time when all the micro-batches complete both the forward and backward passes in both AFAB and 1F1B. Let's look at the optimizations in terms of compute by reducing the bubble.

### Interleaved 1F1B
Interleaved 1F1B is an extension of 1F1B where pipeline parallelism splits the model into more chunks than there are GPUs, assigning multiple non-contiguous chunks (virtual stages) to each GPU in an interleaved manner.

Let's consider a 16-layer model and how the layers are distributed in the 1F1B and Interleaved 1F1B parallelism approaches:

**1F1B:**   
GPU 1 - 1, 2, 3, 4  
GPU 2 - 5, 6, 7, 8   
GPU 3 - 9, 10, 11, 12  
GPU 4 - 13, 14, 15, 16  

**Interleaved 1F1B:**  
GPU 1 - 1, 2, 9, 10  
GPU 2 - 3, 4, 11, 12  
GPU 3 - 5, 6, 13, 14   
GPU 4 - 7, 8, 15, 16  

Because the layers on each GPU are not contiguous, a single forward pass for a micro-batch cannot be completed on each device in one pass. So a micro-batch goes through all the GPUs for the first half of the layers and then comes back to GPU 1 to go through the GPUs again for the second half of the layers. So here, it performs the forward pass for the first half, the forward pass for the second half, the backward pass for the second half, and the backward pass for the first half. It involves a communication tradeoff, as each micro-batch has to pass through all the devices multiple times (twice here) to complete a single forward and backward pass, adding communication overhead in exchange for a smaller pipeline bubble

Interleaved 1F1B follows the same 3-state mechanism (warmup, steady state, and cooldown), except that in this approach, it processes a forward pass before a backward pass during the steady state.
![](Pasted%20image%2020261221195625.png)
Let's look at the scheduling mechanism of Interleaved 1F1B:

Warmup rule is $\min\!\big(M \cdot v,\; (v-1)g + 2(P-r-1) + 1\big)$
- $M$ - Number of micro-batches per training step (8)
- $v$ - Number of model chunks (virtual stages) per GPU (2)
- $P$ - Pipeline parallel size (4 GPUs)
- $g$ - Micro-batch group size per virtual stage (defaults to $P$)
- $r$ - Rank of the GPU (0-indexed: 0–3)

GPU 1 - 11  
GPU 2 - 9   
GPU 3 - 7  
GPU 4 - 5

At $t = 4$, micro-batch 1 completes its forward pass for the first half on GPU 4, and its activations are sent back to GPU 1 to process the second half of the forward pass—and this process continues. Because the warmup count is higher, GPU 1 can run 11 forward passes before its first backward pass (whereas standard 1F1B could run only 4 forward passes), and each GPU is later capped by the warmup rule and goes into idle mode. At $t = 9$, GPU 4 starts the backward pass for micro-batch 1, and once it finishes, the activation gradients are sent to GPU 3. Here is the crucial difference: whereas standard 1F1B processes the incoming activation gradients first once capped by the warmup rule, Interleaved 1F1B processes the activations for micro-batch 3 (second half, F3b) received from GPU 2 before running B1. This happens because the schedule is written to run the forward pass before the backward pass. The same behavior applies across the other GPUs, where GPU 2 processes F5 before B1 and GPU 1 processes F7 before B1. That is not the case for the last device (GPU 4), which calculates the loss after F1b and directly starts the backward pass.

Then the process enters the steady state, where forward and backward passes alternate. Note that there is an important scheduling detail at $t = 35$, where the activation gradients are sent to GPU 1 from GPU 2, but GPU 1 doesn't process them right away because no forward pass has run in that slot yet. So it defers the backward pass during that forward-pass slot and processes it later at $t = 36$. Later, the system enters the cooldown state and performs only backward passes, so there is no forward-or-backward preference anymore—it processes the activation gradients in order as they arrive and completes all remaining micro-batches.

Note: the t is technically half of what a actual forward pass or backward pass consumes because only half of the group of layers in a GPU are processed. t is represented in a natural scale for easier representation but it doesn't actually represents the actual processing time.
### Zero Bubble

Zero Bubble is an optimization approach that reduces the bubble (idle GPU time) by filling the idle slots left in 1F1B—leaving no bubble in the steady state and filling the idle gaps that normally show up around the warmup and cooldown states (leaving little to no bubble once backward passes begin).

Zero Bubble is built on how backpropagation works. In typical backpropagation, the process involves gradient calculations with respect to both weights and activations. But if we look closely, earlier layers only depend on the gradients with respect to activations, not the gradients with respect to weights, for their calculations. Yes, gradients for both activations and weights are needed to complete backpropagation, but only the gradients with respect to activations are needed to calculate the gradients for earlier layers—not the gradients with respect to weights. So it processes only the activation gradients right away and calculates the weight gradients later (using them to fill idle bubble slots).

Let's consider a simple example of two sequential matrix multiplication layers (where Layer 1's output becomes Layer 2's input, $X_2 = Y_1$):

$$\text{Layer 1: } Y_1 = X_1 W_1, \qquad \text{Layer 2: } Y_2 = X_2 W_2 \quad (X_2 = Y_1)$$

Once the loss $L$ is calculated from $Y_2$, the incoming gradient $\frac{\partial L}{\partial Y_2}$ starts backpropagation at Layer 2.

**Layer 2 backward pass:**

$$\frac{\partial L}{\partial X_2} = \frac{\partial L}{\partial Y_2} W_2^\top \quad \text{(activation gradient)}, \qquad \frac{\partial L}{\partial W_2} = X_2^\top \frac{\partial L}{\partial Y_2} \quad \text{(weight gradient)}$$

**Layer 1 backward pass** (since $X_2 = Y_1$, Layer 1 receives $\frac{\partial L}{\partial Y_1} = \frac{\partial L}{\partial X_2}$ from Layer 2):

$$\frac{\partial L}{\partial X_1} = \frac{\partial L}{\partial Y_1} W_1^\top \quad \text{(activation gradient)}, \qquad \frac{\partial L}{\partial W_1} = X_1^\top \frac{\partial L}{\partial Y_1} \quad \text{(weight gradient)}$$

Notice that both equations in Layer 1 depend only on $\frac{\partial L}{\partial Y_1}$ (which is $\frac{\partial L}{\partial X_2}$, Layer 2's activation gradient)—neither equation uses Layer 2's weight gradient ($\frac{\partial L}{\partial W_2}$).

Let's consider the example. Since there are two layers, after calculating the loss, backpropagation is performed to optimize the weights. However, the actual weight gradient calculation for a layer depends on its saved forward activations and the activation gradient from the next layer—and each layer's activation gradient calculation depends on the next layer's activation gradients. So activation gradients are the important dependency. That is why activation gradients are calculated first, and the actual goal of optimization (calculating the weight gradients to update the weights) can be performed once we have the activation gradients to compute them. Each layer doesn't need any more information from other layers once it has the activation gradient. So that dependency is resolved first, and each layer's weight gradients can be computed independently.

It builds on the 1F1B approach to schedule the computation.
![](Pasted%20image%2020261221195639.png)


**Warmup Rule:**
$$\min\!\left(M,\; P - r,\; \left\lfloor\dfrac{(P-r-1)(F+B_I)}{F}\right\rfloor + 1\right)$$
(where $F$ is the forward pass time and $B_I$ is the backward pass time for activation gradients; here $F = 1t$ and $B_I = 1t$)

GPU 1 - 4  
GPU 2 - 3   
GPU 3 - 2   
GPU 4 - 1  

Each GPU performs its warmup forward passes and then enters an idle state (except GPU 4, which starts the backward pass right away), as regulated by the warmup rule. At $t = 4$, the forward pass for micro-batch 1 is completed on GPU 4, which then starts the backward pass for activation gradients on the same device at $t = 5$ and sends the activation gradients to GPU 3. Unlike Interleaved 1F1B, it generally starts with the backward pass for activation gradients first before running another forward pass once capped. Looking even more closely at $t = 9$ on GPU 1: micro-batch 5 is held back by the warmup cap, yet GPU 1 still performs the backward pass for weight gradients (for micro-batch 1) to fill the slot and free its activations. At $t = 10$, both the activation gradients received from GPU 2 (for micro-batch 2) and the forward pass for micro-batch 5 are waiting, and micro-batch 5's forward pass takes priority—so the forward pass is performed instead of the backward pass.

Later, each GPU enters the cooldown state and performs the remaining backward passes for activation gradients and weight gradients.

Zero Bubble is an efficient approach because there is no idle time once each GPU enters the steady state and cooldown state. GPUs sit idle only because of the sequential nature of the model—earlier GPUs have to process and send activations—and the warmup gap while waiting for the first activation gradients to come back.

Zero Bubble reduces the bubble size and completes the forward and backward passes for all micro-batches in significantly less time, without the extra communication overhead of Interleaved 1F1B.

### Dual Pipeline
DualPipe (Dual Pipeline) is a pipeline parallelism approach that combines ideas from Interleaved 1F1B (multiple chunks per GPU) and Zero Bubble (splitting the backward pass) with bidirectional scheduling.
![](Pasted%20image%2020261222214944.png)
src: https://doi.org/10.48550/arXiv.2412.19437

I tried to replicate the DualPipe scheduling mechanism, but it is a complex approach, so I prefer to use the actual diagram from the DeepSeek-V3 technical report.

DualPipe assigns two layer chunks to each GPU like Interleaved 1F1B, except instead of routing a micro-batch back to the same devices to finish the forward pass, it replicates each chunk across a mirrored pair of GPUs. Let's look at the configuration for a 16-layer model across 8 GPUs:

GPU 1 - 1, 2, 15, 16  
GPU 2 - 3, 4, 13, 14  
GPU 3 - 5, 6, 11, 12   
GPU 4 - 7, 8, 9, 10  
GPU 5 - 7, 8, 9, 10   
GPU 6 - 5, 6, 11, 12  
GPU 7 - 3, 4, 13, 14  
GPU 8 - 1, 2, 15, 16  

GPUs 5–8 mirror the layer configuration of GPUs 1–4, so each chunk sits on two opposite GPUs in reverse order—layers 1–8 run left to right on GPUs 1–4 (and in reverse on GPUs 8–5), while layers 9–16 run left to right on GPUs 5–8 (and in reverse on GPUs 4–1). Let's trace the processing to understand it better: at $t = 4$, when GPU 4 finishes the forward pass for micro-batch 0 (layers 7 and 8), in a 4-GPU Interleaved 1F1B setup it would send the activations back to GPU 1 to process the next layers. Here, because layers 9 and 10 are on GPU 5, it sends the activations to GPU 5 instead—and since the remaining layers sit on consecutive GPUs, the micro-batch continues straight through GPUs 5–8. The point-to-point communication stays strictly between neighboring GPUs without jumping back to GPU 1, and the real trick is the symmetric setup.

Look at the direct symmetry next to the forward pass of micro-batch 0, where the background slots don't show a micro-batch number—does that mean the GPU isn't processing anything and sits idle? No.

Because of that symmetry, a second stream of micro-batches can start from the last device, GPU 8, and move backward through the GPUs ($r$ to $r - 1$) to perform its forward pass. Traditionally, the forward pass travels only from device $r$ to $r + 1$, whereas DualPipe feeds micro-batches from **both ends**—sending forward passes from $r$ to $r + 1$ (starting at GPU 1) and symmetrically from $r$ to $r - 1$ (starting at GPU 8). That bidirectional flow is the huge advantage of this approach.

It also follows the Zero Bubble technique to separate the activation gradient calculation from the weight gradient calculation.

Pipeline parallelism distributes a model across GPUs in groups of layers, and each approach tries to find a good tradeoff among memory, compute, and communication—where approaches like 1F1B focus on reducing activation memory, and Zero Bubble (along with DualPipe) focuses on improving GPU utilization with smaller bubble sizes.


**References:**
1. [The Ultra-Scale Playbook - a Hugging Face Space by nanotron](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=pipeline_parallelism)
2. [Building a distributed training framework from first principles](https://youtu.be/XoGvCBRnwLs?si=OmlKlhKewog-7Ikv)