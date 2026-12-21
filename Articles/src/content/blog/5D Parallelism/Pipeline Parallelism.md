---
title: Pipeline Parallelism
description: Pipeline Parallelism(G Pipe, 1F1B, Zero Bubble)
category: 5D Parallelism
date: 2026-12-21
---

As LLMs grow from billions to trillions of parameters, a single GPU can't store all of them. The model has to be distributed across GPUs. Pipeline Parallelism distributes the model across GPUs by dividing it into groups of layers and processing each group sequentially. Since LLMs have sequential Transformer blocks, those blocks are distributed across GPUs.

Let's consider a model with 8 layers that is distributed across 4 GPUs.

Pipeline Parallelism with 4 GPUs is denoted as PP=4. The number of GPUs in the system is defined as the world size (while rank is each individual GPU's ID, usually starting from 0), so in a 4-GPU system, the world size is 4.

The 8 layers can be distributed across 4 GPUs, where each GPU processes 2 layers.

Since an LLM's Transformer blocks are sequential, each GPU doesn't perform work independently. Let's look at the diagram, where GPU 1 performs the processing for layers 1 and 2 and then sends the activations to GPU 2; until then, GPU 2 sits idle and doesn't perform any work. GPU 2 performs the processing for layers 3 and 4 and shares the activations with GPU 3, which then processes layers 5 and 6 and gives the activations to GPU 4, which processes layers 7 and 8.

After performing the forward pass for all the layers, GPU 4 (which holds the final layers) computes the loss, and the backward pass now has to be performed. Since the backward pass always starts from the last layers, the same GPU performs the backward pass for layers 8 and 7 and then shares the gradients with GPU 3, which then performs the gradient calculation for layers 6 and 5 and shares the gradients with GPU 2, which then performs the gradient calculation for layers 4 and 3 and shares the gradients with GPU 1, which then calculates the gradients for layers 2 and 1.

![](Pasted%20image%2020261220164542.png)
Now, both the forward and backward passes are completed.

The naive pipeline parallelism approach of distributing a model across GPUs into groups of layers, since a single GPU can't store all the parameters of the model, satisfies the memory aspect, but the other core aspect of the parallelism approach is compute, which is underutilized.

LLMs have sequential Transformer blocks. The word "sequential" is contrary to the parallelism approach. Parallelism is built on the principle of processing work simultaneously (ideally independently). As shown in the diagram, there is a lot of time when a GPU is idle and doesn't perform any operations. There is more time when a GPU doesn't perform any operations than when it is performing operations, which again confirms that the compute is underutilized, and the time slots where a GPU is idle are typically referred to as **bubbles** (collectively, the **pipeline bubble**). Naive pipeline parallelism has a large bubble. Let's look at other pipeline parallelism techniques to see how the bubble is reduced and how the compute is utilized effectively.
### GPipe (AFAB)
Instead of processing a whole batch, the All-Forward, All-Backward (AFAB) mechanism processes micro-batches. Each batch is split into multiple micro-batches. When GPU 1 is performing the forward pass for micro-batch 2, GPU 2 can process the forward pass for micro-batch 1. So it makes sure that the GPUs are utilized better than when processing a whole batch.

![](Pasted%20image%2020261221195509.png)

>In this diagram, the numbers 1, 2, 3, ... represent the micro-batches, whereas the previous diagram represented each layer (so in the backward pass, the layers were processed in reverse order). In this diagram, since the numbers represent batches, the notation is not reversed—though within each micro-batch, the layers are still processed backwards. All the following diagrams represent micro-batches, not layers.

The time $T$ notation in the diagram is not based on any scale; it is used to show how each approach reduces the total execution time and is for representation purposes only.

Importantly, each forward pass for a micro-batch is represented as $1t$, while the backward pass for a micro-batch is represented as $2t$, as you can see from the size difference in the representation.

$$Y = XW$$

In the forward pass, there is a matrix multiplication between the input and the weights. In the backward pass, however, there are two calculations—finding the gradient with respect to the input activations ($X$) and finding the gradient with respect to the weights ($W$)—where each involves one matrix multiplication:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top, \qquad \frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$$

(where $L$ is the loss and $\frac{\partial L}{\partial Y}$ is the incoming gradient from the next layer). So there are two matrix multiplication operations in the backward pass, while the forward pass performs only one matrix multiplication. For this example, it is one matrix multiplication in the forward pass and two matrix multiplications in the backward pass, though that is not always the case—a forward pass can have $n$ matrix multiplications and other binary and unary operations. Still, it is generally considered that the backward pass takes roughly 2x the time of the forward pass, so the backward pass is represented as $2t$ and the forward pass is represented as $1t$.

Even though it processes batches as micro-batches, activation memory is still a bottleneck. Consider GPU 1: until it performs the backward pass for micro-batch 1, it still has to store those activations. GPU 1 is not only storing activations for micro-batch 1—it also needs to store them for all the other micro-batches until their respective backward passes are performed to free the activations.

Still, there is a significant bubble (GPU idle time) and high activation memory consumption.

### 1F1B
1 Forward 1 Backward (1F1B) interleaves forward and backward passes across micro-batches instead of running all forward passes first and all backward passes afterward. Because each earlier micro-batch finishes its backward pass much sooner, the activation memory consumption is reduced significantly.
![](Pasted%20image%2020261221195603.png)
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

Even though 1F1B reduces activation memory significantly, the total execution time is still the same as AFAB—the time when all the micro-batches complete both the forward and backward passes is 33 in both AFAB and 1F1B. Let's look at the optimizations in terms of compute by reducing the bubble.

> 1F1B diagrams are sometimes shown using two scheduling styles (loosely called "memory-bound" and "compute-bound" representations). The diagram above follows the strict memory-capped approach using the warmup rule, whereas the following diagram uses a relaxed approach that doesn't strictly follow the warmup rule and processes extra micro-batches earlier (which doesn't change the total execution time here, though it holds more activations in memory). Online, there is a mix of strict and relaxed scheduling representations across NVIDIA blogs, research papers, and Zero Bubble articles. So I have added the second schedule as well—don't get confused by the different schedules, like I did.![](Pasted%20image%2020261221195528.png)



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

Because the layers on each GPU are not contiguous, a single forward pass for a micro-batch cannot be completed on each device in one visit. So a micro-batch goes through all the GPUs for the first half of the layers and then comes back to GPU 1 to go through the GPUs again for the second half of the layers. So here, it performs the forward pass for the first half, the forward pass for the second half, the backward pass for the second half, and the backward pass for the first half. It involves a communication tradeoff, as each micro-batch has to pass through all the devices multiple times (twice here) to complete a single forward and backward pass, adding communication overhead in exchange for a smaller pipeline bubble

Interleaved 1F1B follows the same 3-state mechanism (warmup, steady state, and cooldown), except that in this approach, it processes a forward pass before a backward pass during the steady state.
![](Pasted%20image%2020261221195625.png)


### Zero Bubble

Zero Bubble is an optimization approach that reduces the bubble (idle GPU time) by filling the idle slots left in 1F1B—leaving no bubble in the steady state and filling the idle gaps that normally show up around the warmup and cooldown states (leaving little to no bubble once backward passes begin).

Zero Bubble is built on how backpropagation works. In typical backpropagation, the process involves gradient calculations with respect to both weights and activations. But if we look closely, earlier layers only depend on the gradients with respect to activations, not the gradients with respect to weights, for their calculations. Yes, gradients for both activations and weights are needed to complete backpropagation, but only the gradients with respect to activations are needed to calculate the gradients for earlier layers—not the gradients with respect to weights. So it processes only the activation gradients right away and calculates the weight gradients later (using them to fill idle bubble slots).

It builds on the 1F1B approach to schedule the computation.
![](Pasted%20image%2020261221195639.png)
Zero Bubble reduces the bubble size and completes the forward and backward passes for all micro-batches in significantly less time, without the extra communication overhead of Interleaved 1F1B.