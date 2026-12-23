---
title: Data Parallelism
description: 5D Parallelism Foundations and Data Parellelism
date: 2026-12-17
category: 5D Parallelism
---
# 5D Parallelism
GPUs are designed for parallel performance, whereas a traditional CPU performs operations in a sequential manner. Even though GPUs are massive in terms of parallel operations, a single GPU cannot perform these computations due to the growing scale of data and model parameters. Frontier models are now trained on thousands of GPUs.

Multiple GPUs are orchestrated to perform operations at a higher scale. It is like bringing parallelism across multiple GPUs, which are themselves designed for parallelism.
blog series on 5D Parallelism is written based on the Hugging Face Ultra-Scale Playbook

> Blog series on 5D Parallelism is written based on the [Hugging Face Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

![](Pasted%20image%2020261219083110.png)

5D parallelism mainly refers to 5 techniques: Data Parallelism, Tensor Parallelism, Pipeline Parallelism, Context Parallelism, and Expert Parallelism. Among them, Data Parallelism is the only technique that orchestrates data across multiple GPUs, whereas the other techniques orchestrate the model architecture across GPUs, so they are commonly referred to as Model Parallelism techniques. Even though 5D parallelism techniques are designed around data and models, they eventually try to optimize the following factors. Let's explore them before going through each parallelism technique:

- Memory
- Compute
- Communication

## Memory
In a GPU, memory is occupied by the data, the model parameters, and the CUDA runtime. Let's ignore the CUDA runtime as it is a constant of around 2 GB. In the context of training, "data" refers to the training data that needs to be stored. The storage of a model is completely different between training and inference. In inference, the model simply refers to the parameters (weights). But in training, it contains many components to optimize the parameters.

Let's look deep into the Model (Training):
- Model Parameters
- Activations
- Gradients
- Optimizer

Model Parameters refer to the weights and biases of the model. In backpropagation, the gradients of the weights are calculated and used to optimize the weights.

All of this makes sense—but what is this activation? Does "activations" refer to the activation function?


Let's explore backpropagation in detail.

$$Y = XW + B$$

Let's assume there is a Loss $L$, and we want to find the derivative of the Loss with respect to $W$.

$$\frac{\partial L}{\partial W} = \frac{\partial L}{\partial Y} \frac{\partial Y}{\partial W}$$

If we calculate $\frac{\partial Y}{\partial W}$, it is $X^T$.

What this means is that we want the derivative of $Y$ with respect to $W$, which depends on $X$. So the input $X$ is needed to calculate the gradients. Therefore, these values are stored to calculate the gradients. Activations are not limited to the input $X$; activations refer to the values passed forward through the layers. So all intermediate values are stored for calculating gradients.

Let's consider a neural network with 2 inputs, 3 neurons in the first layer, 3 neurons in the second layer, and 1 output (as shown in the diagram). Here, activations refer to the outputs produced by $A_1, A_2, A_3, B_1, \dots$
So all these intermediate output values (cache) are stored for calculating gradients, which are referred to as activations. Therefore, activations also consume memory.
![](Pasted%20image%2020261219175308.png)

Memory Consumption of a Model in Training (Mixed-Precision Training):
- Model Parameters – $2 \text{ bytes} \times N$
- Gradients – $2 \text{ bytes} \times N$
- Optimizer – $(4 \text{ bytes} + 4 \text{ bytes}) \times N$
- Master Weights – $4 \text{ bytes} \times N$
- Activations – $2 \text{ bytes}$ (dynamic)

Mixed-precision training is the common approach for training language models. It uses BF16 instead of FP32: FP32 consumes 4 bytes ($1 \text{ byte} = 8 \text{ bits}$), whereas BF16 consumes only 2 bytes while maintaining the same dynamic range as FP32. So each parameter consumes 2 bytes. The memory for model parameters, activations, and gradients makes sense since each uses 2 bytes per element. **Why does the optimizer consume more memory than the others?**

Adam or AdamW is the most common optimizer used in training, and it maintains two states for each parameter: momentum ($m_t$) and velocity/variance ($v_t$).

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Because Adam tracks both momentum ($m_t$) and velocity ($v_t$) separately—and stores them in FP32 to preserve numerical precision—each state requires 4 bytes per parameter. As a result, the optimizer consumes $(4 + 4) = 8 \text{ bytes}$ per parameter.

Technically, we also need a master copy of the BF16 weights in FP32 because certain weight updates require higher precision to prevent numerical issues (such as rounding small updates to zero). That is why an FP32 copy of the model weights is stored.

Activations also consume 2 bytes per element, but unlike the other components, activation memory is not static—it is dynamic (it scales with batch size and sequence length). However, researchers have derived a formula to estimate the number of parameters in a standard LLM architecture:

$$N = h \cdot v + L \cdot (12h^2 + 13h) + 2h$$

Now we know which components are involved in the model during training, how each component is stored, and how much memory it consumes. Let's explore some common methods used to efficiently manage memory during training.

### Activation Recomputation
Activations are intermediate output values of each layers used to calculate the gradients. As the Activations are needed only in the backward propagation, activation recomputation compute those activation again in the backward pass instead of storing it in the forward pass. As the activation are not stored in the forward pass, it saves memory. But calculating the activation in backward pass is like performing the forward pass again. It adds more compute. To balance this, only a selected activations are stored. where the backward propagation computes activations for the discarded layers and uses the stored activation.
Let's consider the neural network which has 4 hidden layers. 
Gradient Checkpointing stores the intermediate outputs from the layer 2 and layer 4 in the gradient checkpoint 1 and 2 respectively.
the Intermediate outputs from layer 1 and layer 3 are discarded. During the backward propagation
Layer 4 - uses the activations in the gradient checkpoint 2 and compute the gradients
Layer 3 - No Activation is present. It uses the activations stored in the gradient checkpoint 1 for the layer 2 and perform the forward pass for layer 3. Activations in the gradient checkpoint 1 is considered as the input for the layer 3. After completing the forward pass it has the activations for layer 3 and compute the gradient
Layer 2 - Uses the activations stores in the gradient checkpoint 1 and computes the gradients
Layer 1 - Layer 1 doesn't has stored activations in the gradient checkpoint or no previous stored gradient checkpoint to perform forward pass. But along with gradient checkpoints for the activation, the input x is always stored. for those initial layers which doesn't has any gradient checkpoints the input x is used to perform the forward pass to get the activations which is then used to calculate the gradients.

All the activations calculated during the backpropagation are discarded once they are utilized. after computing layer 3 gradient the computed activations are not needed so it is discarded. likewise after computing gradients for layer 1 the computed activations are discarded.
![](Pasted%20image%2020261220090829.png)
Activation recomputation reduces the memory consumption by the activations but it increases the compute overload during the backward propagation. Activation Recomputation is a tradeoff approach to balance the memory for activations and compute.
Selection of the gradient checkpoint decides the memory reduction for activation and compute overhead in the backward propagation.

### Gradient Accumulation

In a typical neural network, the input is multiplied by the weight matrix during the forward pass, and then the loss is calculated. After calculating the loss, the gradients of the loss with respect to the activations and weights are computed, and these gradients are used to optimize the weights with the goal of reducing the loss. After a set of iterations, the loss decreases and the model converges.

Gradient accumulation optimizes memory usage during training. In this technique, a large batch is split into smaller **micro-batches**:

$$\text{global batch size} = \text{micro-batch size} \times \text{gradient accumulation steps}$$

Instead of calculating the gradients and updating the weights after every micro-batch, gradient accumulation computes the gradients for each micro-batch without performing the optimizer step. Instead, it accumulates (sums) the gradients across multiple micro-batches and performs a single optimizer step using the averaged accumulated gradients.

For example, consider a batch that requires 25 micro-batch forward/backward passes, with gradient accumulation steps of 5. Instead of performing 25 optimizer steps, only 5 optimizer steps are performed. Because we accumulate into the same gradient buffer rather than storing every micro-batch's activations simultaneously in memory, we significantly reduce peak activation memory consumption. Technically, performing fewer optimizer steps reduces optimizer overhead, but running forward and backward passes sequentially on smaller micro-batches increases the overall step time. Therefore, gradient accumulation reduces memory usage at the cost of increased training time.

## Compute
Compute refers to efficiently utilizing the computational capability of a GPU. It mainly involves matrix multiplications and making effective use of CUDA and Tensor Cores. We should utilize this expensive hardware fully to get the best return out of it.

## Communication

Optimizing memory and compute is common because people experience both on a single GPU, whereas communication becomes a factor when orchestrating multiple GPUs. GPU communication focuses on transferring data between GPUs, unlike internal GPU communication, which involves the memory hierarchy (size and latency) within a single GPU.

Accessing memory within a GPU has much lower latency than accessing data from another GPU. For example, an NVIDIA H100 GPU has an internal memory bandwidth of **3.35 TB/s**. When scaling to multiple GPUs:

**Within a Node (Intra-node):** 8 GPUs are connected together using **NVLink** and a routing mechanism called **NVSwitch** to form a **Node**. On the H100, **NVLink 4** provides a bidirectional bandwidth of **900 GB/s** per GPU, keeping latency manageable within the node.
![](Pasted%20image%2020261220093416.png)

**Across Nodes (Inter-node):** Connecting multiple nodes is typically done via **InfiniBand NDR**, which offers a bandwidth of 50 GB/s per link. This introduces significantly higher latency than intra-node communication.
![](Pasted%20image%2020261220092912.png)

These bandwidth differences show that GPU communication adds significant latency to the system, directly affecting GPU throughput. Because of this, **intra-node** communication (within the same node) is strongly preferred over **inter-node** communication (across nodes).

Ultimately, orchestrating multiple GPUs involves balancing trade-offs among **Memory**, **Compute**, and **Communication**.
# Data Parallelism

Let's consider a model that can fit on a single GPU, with a dataset so large that processing it sequentially on one GPU would be far too slow. Normally, datasets are streamed in batches from disk or CPU RAM and processed one batch at a time. When we have multiple GPUs, we can utilize them to increase training throughput—processing more tokens in parallel per step and speeding up overall training time. To do that, we shard the data and distribute a batch shard to each GPU. Since modern models are also too large to fit on a single GPU—which we will explore in detail under Model Parallelism techniques—let's focus solely on the data for now.

Let's shard the data into $N$ parts, store those $N$ shards across $N$ GPUs, and train the model on each shard independently. It sounds so simple—we've utilized all the GPUs and sped up training time. **No!** Training a model on different shards of data independently will result in $N$ different models. After training, we would be left with $N$ models across $N$ GPUs. But we don't want $N$ models—we want 1 model trained on all the data.
![](Pasted%20image%2020261220112232.png)

Let's focus on why we end up with $N$ models instead of 1: the weights of the model across the $N$ GPUs diverge. Initially, all models are initialized with the same weights. However, when each model sees different data, it calculates different losses, computes different gradients, and updates its weights independently, resulting in $N$ different models.

To fix that, we need the same weights across all GPUs. The weights diverge during the weight update step, which is based on the gradient. So if we have the **same gradient** across all GPUs, we will perform the same weight update, resulting in 1 unified model. But how do we get the same gradient? We use **All-Reduce** to sum the gradients across all GPUs and then divide by $N$ to get the average gradient (ensuring the magnitude stays consistent regardless of how many GPUs we use). Having the same gradient ensures identical weight updates, keeping all models synchronized.
![](Pasted%20image%2020261220112300.png)

Let's explore how these gradients are shared across GPUs:
![](Pasted%20image%2020261219115048.png)
As depicted in the figure above, the gradients from all GPUs are routed to a single GPU, which performs the addition and returns the updated gradient value to the others. It looks simple, but it doesn't scale. A single GPU has to receive values from multiple GPUs, perform the calculation, and then send the results back to all $N$ GPUs. This is not a scalable approach, as a single GPU quickly becomes a communication bottleneck when establishing connections and transferring data to and from every other GPU.

The **Ring All-Reduce** technique is used to handle this synchronization much more efficiently. Let's grab a pen and paper to walk through the Ring All-Reduce algorithm, as it is used repeatedly across almost all parallelism techniques.
## Ring All Reduce

The Ring All-Reduce mechanism arranges the GPUs in a logical ring structure, where each GPU only sends data to its adjacent right GPU and receives data from its adjacent left GPU.
![](Pasted%20image%2020261219120240.png)
The GPUs are arranged in a ring structure, and the arrows confirm that each GPU only sends data to its right neighbor and receives data from its adjacent left neighbor.

>The reference blog on All-Reduce explains the Reduce-Scatter and All-Gather operations using a table structure with clear visualizations, but it abstracts away the logical ring. I have explained the operations using visuals of the logical ring structure to highlight why this ring topology matters. If this structure feels complex to follow, please check out the reference blog: [All Reduce](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/).
### Reduce-Scatter

The Ring All-Reduce mechanism partitions the data on each GPU into $N$ chunks, where $N$ is the number of GPUs in the system. Here, $N = 5$ (GPUs 0 through 4), and each GPU holds 5 chunks labeled `a`, `b`, `c`, `d`, and `e` (subscripted by the GPU index, e.g., `a0` is chunk `a` on GPU 0).

![](Pasted%20image%2020261219122252.png)


Before walking through each iteration, let's establish a few simple rules to make the flow easier to follow:
- The $\star$ symbol marks the GPU where the data transfer cycle starts in that iteration.
- Each phase performs $N - 1$ iterations (here, $5 - 1 = 4$ iterations).
- Each iteration's cycle starts at the next GPU after the previous iteration's starting GPU (and ends back at that same starting GPU).
- In every iteration, the starting GPU ($\star$) always sends the first chunk (`a`) to its right neighbor. Each subsequent GPU in the cycle receives a chunk from its left neighbor, adds it to its respective chunk, and forwards the next chunk (`b`, then `c`, then `d`, then `e`) to its right neighbor.

**Iteration 1:**
- GPU 0 sends `a0` to GPU 1, which adds it to its respective chunk to form `a0 + a1`.
- GPU 1 sends `b1` to GPU 2, which adds it to its respective chunk to form `b1 + b2`.
- GPU 2 sends `c2` to GPU 3, which adds it to its respective chunk to form `c2 + c3`.
- GPU 3 sends `d3` to GPU 4, which adds it to its respective chunk to form `d3 + d4`.
- GPU 4 sends `e4` to GPU 0, which adds it to its respective chunk to form `e0 + e4`.

![](Pasted%20image%2020261219124347.png)
Iteration 1 is complete: the cycle started and ended at GPU 0 with send and receive operations.

**Iteration 2:**
- GPU 1 sends `a0 + a1` to GPU 2, which adds it to its respective chunk to form `a0 + a1 + a2`.
- GPU 2 sends `b1 + b2` to GPU 3, which adds it to its respective chunk to form `b1 + b2 + b3`.
- GPU 3 sends `c2 + c3` to GPU 4, which adds it to its respective chunk to form `c2 + c3 + c4`.
- GPU 4 sends `d3 + d4` to GPU 0, which adds it to its respective chunk to form `d0 + d3 + d4`.
- GPU 0 sends `e0 + e4` to GPU 1, which adds it to its respective chunk to form `e0 + e1 + e4`.
![](Pasted%20image%2020261219124418.png)
Iteration 2 is complete: the cycle started and ended at GPU 1 with send and receive operations.

**Iteration 3:**
- GPU 2 sends `a0 + a1 + a2` to GPU 3, which adds it to its respective chunk to form `a0 + a1 + a2 + a3`.
- GPU 3 sends `b1 + b2 + b3` to GPU 4, which adds it to its respective chunk to form `b1 + b2 + b3 + b4`.
- GPU 4 sends `c2 + c3 + c4` to GPU 0, which adds it to its respective chunk to form `c0 + c2 + c3 + c4`.
- GPU 0 sends `d0 + d3 + d4` to GPU 1, which adds it to its respective chunk to form `d0 + d1 + d3 + d4`.
- GPU 1 sends `e0 + e1 + e4` to GPU 2, which adds it to its respective chunk to form `e0 + e1 + e2 + e4`.
![](Pasted%20image%2020261219124436.png)
Iteration 3 is complete: the cycle started and ended at GPU 2 with send and receive operations.

**Iteration 4:**
- GPU 3 sends `a0 + a1 + a2 + a3` to GPU 4, which adds it to its respective chunk to form `a0 + a1 + a2 + a3 + a4`.
- GPU 4 sends `b1 + b2 + b3 + b4` to GPU 0, which adds it to its respective chunk to form `b0 + b1 + b2 + b3 + b4`.
- GPU 0 sends `c0 + c2 + c3 + c4` to GPU 1, which adds it to its respective chunk to form `c0 + c1 + c2 + c3 + c4`.
- GPU 1 sends `d0 + d1 + d3 + d4` to GPU 2, which adds it to its respective chunk to form `d0 + d1 + d2 + d3 + d4`.
- GPU 2 sends `e0 + e1 + e2 + e4` to GPU 3, which adds it to its respective chunk to form `e0 + e1 + e2 + e3 + e4`.
![](Pasted%20image%2020261219124457.png)
Iteration 4 is completed as the cycle started at GPU 3 is ended at GPU 3 with send and receive operations.

Now that the Reduce-Scatter phase is complete ($N - 1 = 4$ iterations), each GPU holds the fully summed result for one unique chunk across all 5 GPUs:
- GPU 0 holds the sum of chunk `b` (chunk 2) from all GPUs.
- GPU 1 holds the sum of chunk `c` (chunk 3) from all GPUs.
- GPU 2 holds the sum of chunk `d` (chunk 4) from all GPUs.
- GPU 3 holds the sum of chunk `e` (chunk 5) from all GPUs.
- GPU 4 holds the sum of chunk `a` (chunk 1) from all GPUs.

### All-Gather

In the Reduce-Scatter phase, the received values are added to their respective chunk. In the All-Gather phase, the received values directly replace (update) their respective chunk.

**Iteration 1:**
- GPU 4 sends chunk `a` to GPU 0, which receives and updates its respective chunk to hold `a`.
- GPU 0 sends chunk `b` to GPU 1, which receives and updates its respective chunk to hold `b`.
- GPU 1 sends chunk `c` to GPU 2, which receives and updates its respective chunk to hold `c`.
- GPU 2 sends chunk `d` to GPU 3, which receives and updates its respective chunk to hold `d`.
- GPU 3 sends chunk `e` to GPU 4, which receives and updates its respective chunk to hold `e`.
![](Pasted%20image%2020261219125146.png)
Iteration 1 is complete: the cycle started and ended at GPU 4 with send and receive operations.

**Iteration 2:**
- GPU 0 sends chunk `a` to GPU 1, which receives and updates its respective chunk to hold `a`.
- GPU 1 sends chunk `b` to GPU 2, which receives and updates its respective chunk to hold `b`.
- GPU 2 sends chunk `c` to GPU 3, which receives and updates its respective chunk to hold `c`.
- GPU 3 sends chunk `d` to GPU 4, which receives and updates its respective chunk to hold `d`.
- GPU 4 sends chunk `e` to GPU 0, which receives and updates its respective chunk to hold `e`.
![](Pasted%20image%2020261219125211.png)
Iteration 2 is complete: the cycle started and ended at GPU 0 with send and receive operations.

**Iteration 3:**
- GPU 1 sends chunk `a` to GPU 2, which receives and updates its respective chunk to hold `a`.
- GPU 2 sends chunk `b` to GPU 3, which receives and updates its respective chunk to hold `b`.
- GPU 3 sends chunk `c` to GPU 4, which receives and updates its respective chunk to hold `c`.
- GPU 4 sends chunk `d` to GPU 0, which receives and updates its respective chunk to hold `d`.
- GPU 0 sends chunk `e` to GPU 1, which receives and updates its respective chunk to hold `e`.
![](Pasted%20image%2020261219125229.png)
Iteration 3 is complete: the cycle started and ended at GPU 1 with send and receive operations.

**Iteration 4:**
- GPU 2 sends chunk `a` to GPU 3, which receives and updates its respective chunk to hold `a`.
- GPU 3 sends chunk `b` to GPU 4, which receives and updates its respective chunk to hold `b`.
- GPU 4 sends chunk `c` to GPU 0, which receives and updates its respective chunk to hold `c`.
- GPU 0 sends chunk `d` to GPU 1, which receives and updates its respective chunk to hold `d`.
- GPU 1 sends chunk `e` to GPU 2, which receives and updates its respective chunk to hold `e`.
![](Pasted%20image%2020261219125250.png)
Iteration 4 is complete: the cycle started and ended at GPU 2 with send and receive operations.
Now the All-Gather phase is complete, and each GPU holds the summed value across all GPUs.

GPU Communication of All-Reduce:
All-Reduce is a two-phase operation, where each phase takes $N - 1$ iterations. In each send and receive step, $K / N$ data is transferred, where $K$ refers to the total size of the data (array/buffer) on each GPU.
So an All-Reduce operation transfers $2 \times (N - 1) \times \frac{K}{N}$ data per GPU.


So now we know how gradients are shared across GPUs using All-Reduce, ensuring that all GPUs hold the same gradient values and therefore maintain the same model weights.
![](Pasted%20image%2020261220113725.png)
GPUs perform the forward pass, followed by backpropagation, and then the All-Reduce operation runs to synchronize the gradients. However, if we look at the timeline and how the GPU operates, it does not perform any compute while waiting for the All-Reduce operation to finish. Since our main goal in parallelism is to utilize the GPU efficiently, let's optimize this workflow.
## Overlap Gradient Synchronization
Let's look at the model. A Model is composed of multiple layers. In terms of sequential layers, each layer is processed one after other. let's consider a 3 sequential hidden layer neural network. In the Model the GPU Process the layer 1, 2 and then 3 in the forward pass. In the backward pass it process the layer 3 first, layer 2 and then layer 1.
![](Pasted%20image%2020261220115205.png)
As there is a significant time spend on the gradient synchronization after completing the backward process. Overlap gradient synchronization performs the gradient synchronization performs the synchronization once the tensors in the layers have the gradients instead of waiting for all the gradients to be calculated in the model
![](Pasted%20image%2020261220115228.png)
As Each layer contains multiple tensors, the tensors are sharded and once each shard's gradient is computed then its gradient are synchronized.
In the diagram each layer 3 contains 2 shards of tensors, as 3rd layer's first shard grad is available it performs the gradient synchronization, subsequently each shard calls the all reduce mechanism for gradient synchronization. So GPU computes gradients for subsequent layers, NCCL synchronizes the shards of computed layers tensors. Therefor the waiting time for the GPU is reduced significantly and GPU Compute is utilized efficiently.

## Bucketing Gradients
Instead of performing gradient synchronization for shards of each layer, bucketing gradients groups the gradients of a layers or set of layers into a bucket and then performs gradient synchronization via All-Reduce. This reduces communication overhead by cutting down the number of separate synchronization calls. You can think of this approach as batching operations to use infrastructure resources efficiently—similarly, bucketing gradients reduces communication cost by processing a group of layers together.
![](Pasted%20image%2020261220115241.png)

## Gradient Accumulation
In Gradient Accumulation, the individual forward and backward passes across micro-batches can be processed independently because the model weights remain the same until the optimizer step is performed. The term "independently" is key in parallelism: it means those forward and backward passes can run on different GPUs, after which the gradients are synchronized and the weights are updated in the optimizer step. Therefore, Gradient Accumulation can be combined with Data Parallelism.

In the Data Parallelism approach, the entire model is stored on each GPU. ZeRO (Zero Redundancy Optimizer) techniques optimize this redundancy.

## ZeRO

ZeRO (Zero Redundancy Optimizer) is a memory optimization technique used to reduce redundant memory in LLM training.
- ZeRO-1 - Optimizer State Partitioning
- ZeRO-2 - Optimizer State + Gradient Partitioning
- ZeRO-3 - Optimizer State + Gradient + Parameter Partitioning

### ZeRO-1

In standard Data Parallelism, each GPU holds a complete model and synchronizes the gradients. After synchronization, each GPU holds all the gradients and updates all the weights using the optimizer. This means every GPU performs the exact same optimization step, which is redundant—and more importantly, the optimizer states consume a huge amount of memory. ZeRO-1 optimizes both this memory usage and the redundant computation.

Instead of performing the same optimizer updates on every GPU, each GPU is allocated a shard of parameters and only updates that shard. The model's optimizer states are divided into $N_d$ shards, where $N_d$ is the number of GPUs in the data-parallel group (world size). Each individual GPU is commonly referred to as a rank. ZeRO-1 only updates an assigned shard of parameters on each GPU, not all parameters.

Let's rewind the All-Reduce operation. In the Reduce-Scatter phase, all gradients in the model are split into $N_d$ shards, and after the operation, each GPU ends up with the fully summed (or averaged) gradient shard for its assigned parameter shard. In standard All-Reduce, that shard is then transferred to all other GPUs via the All-Gather phase.

In ZeRO-1, after the Reduce-Scatter operation finishes, each GPU holds the reduced gradient shard for its assigned parameter shard (for example, GPU 0 holds the reduced gradients for the first shard, GPU 1 holds the reduced gradients for the next shard, and so on). Since each GPU runs the optimizer step only on its assigned shard, each GPU ends up with updated weights for that specific shard. To share the updated weights across the cluster, an All-Gather operation is performed on the updated parameter shards so every GPU receives the complete, updated model.

Let's put all the operations together:
- All models perform the forward pass with the same weights across GPUs.
- Loss is calculated.
- Gradients are calculated.
- Reduce-Scatter is performed on the gradients, leaving each GPU with the fully reduced gradient shard for its assigned parameter shard.
- The optimizer step is performed using that reduced gradient shard, updating only that GPU's assigned parameter shard.
- The updated parameter shards are synchronized across all GPUs using the All-Gather operation.
- All models now have the same weights across GPUs, and the next training step's forward pass continues.
![](Pasted%20image%2020261220130232.png)

Let's look at the memory optimization:
$$2N + 2N + \frac{12N}{N_d}$$

- $2N$ - Memory for parameters
- $2N$ - Memory for gradients
- $12N$ - Memory for optimizer states

Because each GPU only holds the optimizer states for its assigned shard, the optimizer state memory is scaled down by the number of data-parallel GPUs ($N_d$).

ZeRO-1 uses the same Reduce-Scatter and All-Gather operations as standard All-Reduce, just performed in a different order (with the optimizer step in between). Therefore, ZeRO-1 optimizes optimizer memory with no extra communication overhead.
### ZeRO-2

ZeRO-2 is an extension of ZeRO-1. In ZeRO-1, each GPU only updates its assigned shard of model parameters during the optimizer step. After the Reduce-Scatter operation, each GPU holds the fully reduced gradients for its own parameter shard, and only that shard of gradients is needed. However, the gradients for the remaining parameter shards are still stored on the GPU even though they are not needed. Since they can be discarded, memory consumption is reduced further, allowing the optimizer step to run more comfortably without hitting OOM errors.

ZeRO-2 simply discards the extra gradient shards that are not used to update the parameter shard on a given GPU. It is a memory optimization technique that does not add any extra communication overhead compared to ZeRO-1.

Let's put it all together:
- All models are initialized with the same weights across GPUs.
- Forward pass is performed.
- Loss is calculated.
- Gradients are calculated.
- Reduce-Scatter is performed on the gradients, leaving each GPU with the fully summed gradient shard for its assigned parameter shard (along with partial gradients for other shards).
- Since the optimizer step is only performed on the parameter shard assigned to that GPU, the remaining gradient shards are discarded to save memory.
- The optimizer step is performed using the reduced gradient shard, updating that GPU's assigned parameter shard.
- The updated parameter shards are synchronized across all GPUs using the All-Gather operation.
- All models now have the same weights across GPUs, and the next training step's forward pass continues.
![](Pasted%20image%2020261220131916.png)

Let's look at the memory optimization:
$$2N + \frac{2N + 12N}{N_d}$$

Because the extra gradient shards are discarded, each GPU only stores the gradient shard corresponding to its assigned parameter shard. As a result, both gradients and optimizer states are scaled down by the number of data-parallel GPUs ($N_d$).
### ZeRO-3

In ZeRO-1 and ZeRO-2, optimizer states (and then gradients) are sharded across GPUs. ZeRO-3 extends this approach by also sharding the model parameters across multiple GPUs. Every previous approach—from naive Data Parallelism to ZeRO-1 and ZeRO-2—keeps a complete copy of the model weights on every GPU. ZeRO-3 instead shards those weights across the GPUs and fetches them on demand during the forward and backward passes.

In ZeRO-1 and ZeRO-2, each GPU holds the full model parameters but only updates its assigned shard. In ZeRO-3, each GPU only stores its assigned parameter shard. During the forward pass, whenever a GPU needs a parameter shard that belongs to another GPU, it collects that shard using an All-Gather operation, computes the forward pass for that shard, and then immediately discards the collected shard—keeping only its own assigned shard in memory.

During the backward pass, the same pattern repeats: each GPU collects the required parameter shards from other GPUs using All-Gather, computes the gradients for those shards, and then discards the collected parameter shards. Once the gradients are computed, a Reduce-Scatter operation gathers and reduces the complete gradients for each GPU's assigned parameter shard, and the optimizer step updates that local shard.

Unlike ZeRO-1 and ZeRO-2, ZeRO-3 does not need a final All-Gather after the optimizer step to synchronize updated weights across GPUs, because no GPU stores the full model permanently. At any point in time, each GPU only holds its assigned parameter shard, temporarily collecting other shards via All-Gather when needed for forward or backward computation, and synchronizing gradients via Reduce-Scatter for its optimizer step.

![](Pasted%20image%2020261220132801.png)

Let's look at the memory optimization:
$$\frac{2N + 2N + 12N}{N_d}$$

ZeRO-3 minimizes static memory usage because parameters, gradients, and optimizer states are all scaled down by the number of data-parallel GPUs ($N_d$). However, it is a communication-heavy approach since it introduces extra All-Gather communication during both the forward and backward passes compared to ZeRO-2.

Data parallelism techniques are designed to efficiently utilize compute, while ZeRO techniques are designed to optimize memory—and both come with communication trade-offs. This sets up the core theme of 5D parallelism: continuously balancing memory, compute, and communication.

References:
1. [The Ultra-Scale Playbook - a Hugging Face Space](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
2. [Vizuara 5D Parallelism Workshop](https://vizuaraai.github.io/5d-parallelism-visual-guide/)
3. [All Reduce - Andrew Gibiansky](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)
4. [ZeRO Optimization: Stages 1, 2, and 3](https://mbrenndoerfer.com/writing/zero-optimization-stages-optimizer-gradient-parameter-partitioning)
5. [Data-Parallel Distributed Training of Deep Learning Models](https://siboehm.com/articles/22/data-parallel-training)
6. [Fully Sharded Data Parallel: faster AI training with fewer GPUs Engineering at Meta -](https://engineering.fb.com/2021/07/15/open-source/fsdp/)




