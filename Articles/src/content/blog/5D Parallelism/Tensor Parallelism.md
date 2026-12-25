---
title: Tensor Parallelism
description: Tensor Parallelism and Sequence Parallelism
category: 5D Parallelism
date: 2026-12-23
---
Pipeline Parallelism distributes model layers across GPUs, but the sequential nature of processing layers introduces bubbles and requires additional optimization techniques to balance compute, memory, and communication. Instead of processing each layer sequentially, what if we split the tensor itself across GPUs? Data parallelism techniques like ZeRO-3 do shard the model across GPUs, but they still involve heavy communication to gather parameters. Let's look at how Tensor Parallelism tackles this directly.

> Blog series on 5D Parallelism is written based on the [Hugging Face Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

Tensor Parallelism splits the model weights (tensors) across GPUs. Since model weights are represented as matrices, let's look at matrix representations first and see how the properties of matrix multiplication enable sharded processing.

**Dot Product:** The dot product is the sum of element-wise multiplications of two vectors. Let's consider $X = [x_{11}, x_{12}]$ and $Y = [y_{11}, y_{12}]$; the dot product is:

$$X \cdot Y = x_{11}y_{11} + x_{12}y_{12}$$

Now let's look at the matrix $C$ resulting from the matrix multiplication of $A$ and $B$:
![](Pasted%20image%2020261224185925.png)

The first row of matrix $C$ is simply the dot product of matrix $A$'s first row ($a_1$) with each column of matrix $B$ ($b_1, b_2, \dots$). Similarly, the second row of $C$ is the dot product of matrix $A$'s second row ($a_2$) with each column of matrix $B$.

If we look at the individual columns of matrix $C$, the first column uses $b_1$ as the common component and each row of $A$ ($a_1, a_2, \dots$) as the changing component. In other words, it is the dot product of each row of $A$ with the first column of $B$.

From these observations, a matrix multiplication result $C$ can be computed by splitting either the **columns** of matrix $B$ or the **rows** of matrix $B$. Because matrix multiplication follows the rule that **the number of columns in the first matrix ($A$) must match the number of rows in the second matrix ($B$)**:

- When we split matrix $B$ across its **columns**, each column slice stays complete from top to bottom—so we still need **all** of matrix $A$ to compute the full dot product for those columns.
- When we split matrix $B$ across its **rows**, we cut right through the inner dimension where the dot product happens—so we must also split matrix $A$ across its **columns** to keep the dimensions matching.

In ML, the input activations $X$ (our matrix $A$) are multiplied by the weight matrix $W$ (our matrix $B$) to produce the output $Y$. Let's see how we can process this multiplication independently across columns or rows of the weight matrix and still get the exact same result as a single, direct matrix multiplication.
![](Pasted%20image%2020261224183552.png)
#### Column Linear

In Column Linear, the columns of the output matrix $Y$ are computed independently. From our matrix multiplication fundamentals, to produce individual columns of $Y$, we split the **columns of the second matrix** (our weight matrix $W$):
![](Pasted%20image%2020261224184605.png)


In this setup, the input matrix $X$ is **replicated** across GPUs while $W$ is split vertically into column shards ($W_1$ and $W_2$). Each GPU multiplies the full $X$ by its assigned column shard of $W$ to produce a complete column of the output ($Y_1$ and $Y_2$). Because each shard already holds a finished column of $Y$, reconstructing the final matrix is simply a matter of concatenating them side-by-side.

Now let's connect this to the collective communication primitives: **Broadcast**, **All-Gather**, and **All-Reduce**.

As a quick refresher, an **All-Reduce** operation consists of **Reduce-Scatter** followed by **All-Gather**:

- In **Reduce-Scatter**, results are split into chunks, transferred across all GPUs, and summed so that each GPU holds the sum of its assigned chunk (for example, GPU 1 holds the sum of chunk 1 across all GPUs, and GPU 2 holds the sum of chunk 2 across all GPUs).
- In **All-Gather**, the results from individual GPUs are gathered together so that all GPUs end up with the complete tensor.

In Column Linear, the operations used are **Broadcast** and **All-Gather**: since every GPU needs the full input $X$ to multiply against its column shard of $W$, $X$ is **broadcasted** to all GPUs. Once each GPU computes its column(s) of $Y$, an **All-Gather** concatenates those columns into the complete output matrix $Y$.
#### Row Linear

Now let's look at Row Linear. If we tried to get independent rows of $Y$ by only splitting the rows of $X$ and keeping all of $W$, we wouldn't be splitting the model weights at all—that would just be Data Parallelism. In Tensor Parallelism, our goal is to shard the **weight matrix $W$** across its **rows**.

Referring back to the dot product rule, the number of columns in $X$ must match the number of rows in $W$. Splitting $W$ horizontally across its rows cuts right through the middle of each dot product:
![](Pasted%20image%2020261224190530.png)

Because each GPU only holds a row slice of $W$, it does not need all of $X$—it only needs the matching column slice of $X$. That is why in Row Linear, **both** matrices are split:

- **Weight matrix $W$** is split across its **rows** ($W_1$ and $W_2$).
- **Input matrix $X$** is split across its **columns** ($X_1$ and $X_2$).

When each GPU multiplies its slice of $X$ by its slice of $W$ ($Y_1 = X_1 \times W_1$ and $Y_2 = X_2 \times W_2$), the result is not a complete row or column of $Y$, but a **partial sum** of every element in $Y$.

To reconstruct the final result, we cannot stitch these matrices side-by-side with an All-Gather. Instead, we add the partial results element-by-element across GPUs:
$$Y = Y_1 + Y_2$$
This is where **All-Reduce** comes in: it sums the partial results from every GPU so that the final output $Y$ matches the exact result of a direct matrix multiplication.

Now, let's bring the sharding of tensors in Row Linear and Column Linear to LLMs.

## TP in LLMs
Large Language Models typically contain most of their weights in the Attention Block and the MLP Block. Let's look at how these weights are sharded, how the weights are distributed across GPUs, and what processing and communication steps are involved.

### Tensor Parallelism in Attention Mechanism

Let's look at a classical Multi-Head Attention (MHA) and then look at how these weights are sharded across GPUs.

Multi-Head Attention extends the self-attention mechanism by splitting the weight matrices $W_q, W_k, W_v$ into individual heads so that each head captures different perspectives of $X$, which produces a rich context vector. The weight matrices are split into individual heads, and each head's weights are multiplied with the input $X$, which then produces the Query, Key, and Value for each head.
![](Pasted%20image%2020261224191649.png)
Each head's Query and Key transpose are multiplied to get the attention score, which is scaled by the square root of the $\text{head dimension}$ ($\sqrt{\frac{\text{Embedding Dimension}}{\text{No. of Heads}}}$) to control the variance, and then causal masking is applied. Softmax converts the attention scores into probabilities to generate the attention weights for each head independently. 
![](Pasted%20image%2020261224191933.png)
Then, the attention weights are multiplied with the Value matrix of each head to produce the context vector of each head. Then all the context vectors are aggregated, but aggregation doesn't share perspectives, so it is then multiplied with the output matrix $W_o$ to generate a final context vector which contains the perspectives of all heads and provides rich context about the input $X$.
![](Pasted%20image%2020261224192442.png)
In this classical MHA, the weights are sharded across columns to split into heads, and the steps till the context vector for each head are independent. Splitting across columns and independent operations indicate that the Column Linear operation can be performed on the sharded weights so that a head or a group of heads can be allocated to a GPU, where each GPU has the input $X$ (no need for broadcasting in TP as each GPU already holds the input $X$) and the heads' weights. Each GPU performs all the operations to generate the context vector for each head independently. The MHA mechanism defaults to applying Column Linear and distributes across GPUs. But let's look at the next step for the context vector: after each GPU/head produces its respective context vector, all the heads' context vectors should be aggregated and multiplied with $W_o$ to produce the final context vector.

Let's look at Row Linear, which shards the rows of the weight matrix, and to match the matrix multiplication rule, the input $X$ is sharded across columns. Now look at the context vector, which is just a grouping of the context vectors of all heads in columns. If we bring that in, the context vector of each head does not need to be grouped, and the weight matrix $W_o$ can be sharded across rows so each GPU can process the output projection on the same GPU, where each GPU holds a row shard of the weight matrix. Now the sharded weights' partial final context vectors on each head have to be summed so that they match the final context vector, so an All-Reduce operation is performed, which brings the final context vector to each GPU. Let's put all the shards and communication operations in a diagram.
![](Pasted%20image%2020261225083637.png)

$W_{q1}, W_{k1}, W_{v1}$ are column-sharded weights of $Q, K,$ and $V$, and the operations performed on those sharded weights (heads) produce the column-sharded context vector through a series of operations. Context vectors 1 and 2, which are column-sharded, match with the Row Linear multiplication rule where the first matrix has to be column-sharded to match with the row-sharded second matrix. So $W_{o1}$ and $W_{o2}$, which are row-sharded, produce the partial final context vectors 1 and 2, which are then summed and synced across GPUs using All-Reduce.

The rank of TP should be $\le$ No. of Heads. A GPU should hold at least one head. The Multi-Head Attention mechanism supports TP natively as one head or a group of heads can be allocated to a GPU, since the number of Query, Key, and Value heads are the same as the number of heads. But attention mechanisms like Grouped-Query Attention and Multi-Query Attention have different head configurations for Keys and Values. So it requires careful attention to orchestrate Tensor Parallelism in the attention mechanism with respect to the kind of mechanism.

Tensor Parallelism uses only the All-Reduce communication operation, while the other operations are performed on the same device. But when increasing the TP size, communication across nodes adds latency, especially when moving from TP = 8 to TP = 16.

### Tensor Parallelism in MLP

Let's consider a traditional MLP Block, explore it, and then look at how to perform Tensor Parallelism on it.

An MLP Block is an Expansion–Contraction block which projects the vector $x$ into a higher dimension so that it can learn representations in higher dimensions (`intermediate_size`), and then returns the learned information by down-projecting the higher dimension (`intermediate_size`) back to the original dimension. It is a simple network designed in an expansion–contraction style.
![](Pasted%20image%2020261225082720.png)


Let's explore the actual process. The up-projection is performed by multiplying $x$ with Linear Layer 1 (weight matrix 1), to which an activation function is applied, and then the up-projected value is multiplied with Linear Layer 2 (weight matrix 2) to produce the output.

To make it simpler, the MLP Block involves two multiplication operations, whereas the Attention Mechanism has native column shards that support Column Linear, and Row Linear is performed only for the matrix multiplication of the final context vector.

In the MLP Block there are no native shards; here it involves two multiplications, so techniques like Row Linear and Column Linear should be performed to shard the weights across GPUs and get the outputs.

Each GPU holds the full $x$ as it is synced across ranks in TP. Now, the weights of Linear Layer 1 and Linear Layer 2 have to be sharded across GPUs.

Let's shard the Linear Layer 1 weights across GPUs using Column Linear. Each shard is distributed across GPUs, and then the sharded results are passed through the activation function, where activation functions like GELU or Swish are element-wise operations performed individually on each element. Before passing to Layer 2, each GPU only holds a shard; let's look at Row Linear. In Row Linear, when the weights are sharded across rows, the corresponding input has to be sharded across columns. Since the intermediate results are already sharded across columns, each GPU simply holds the row-sharded weights of Linear Layer 2. So the 2 linear layers are applied on $x$ following a column split and then a row split. As the Row Linear partial outputs have to be summed back together, it needs an All-Reduce so that the output of the MLP block is the same across all GPUs. As we notice, both the Attention Mechanism and the MLP Block perform Column Linear and Row Linear sequentially. After performing Column Linear, there would normally have to be an All-Gather step in theory to sync the outputs; however, because Row Linear requires the input to be sharded across columns, the All-Gather operation is skipped in the Column Linear step, and Row Linear performs the All-Reduce to synchronize the final outputs.
![](Pasted%20image%2020261225082159.png)
$L1_{W1}$ and $L1_{W2}$ are column-sharded weights of Layer 1, where the results are the column-sharded `intermediate_results_1` and `intermediate_results_2` of Layer 1. These match with the multiplication rule of Row Linear, where $L2_{W1}$ and $L2_{W2}$ are row-sharded weights of Layer 2. The partial outputs $x_1$ and $x_2$ are summed and synced across GPUs using All-Reduce to get the final output $x$.

We performed Column Linear for Layer 1 directly. If we had chosen to perform Row Linear first, the input $x$ would have to be partitioned—which is not a big issue as all GPUs hold the complete $x$, so each GPU just uses its part of $x$—and after Row Linear an All-Reduce is compulsory; then if Column Linear is performed next, it also adds an All-Gather step. So a Row Linear → Column Linear ordering adds more latency. If we choose to perform Row Linear → Row Linear, it adds more latency than all other choices. Column Linear → Column Linear is not preferred because the Column Linear → Row Linear nature of matrix multiplication works well without intermediate communication.
![](Pasted%20image%2020261225085414.png)

Tensor Parallelism shards the weights across GPUs, and it is performed on the Attention and MLP Blocks. But an LLM architecture also includes operations such as LayerNorm and Dropout which require the complete hidden dimension and are not handled by standard Tensor Parallelism.

A typical Transformer Block diagram is displayed with the Attention Block, MLP Block, and LayerNorm, and it doesn't include Dropout. This is because Dropout is performed within the Attention Block and MLP Block—it applies dropout before sending the output to the next block.

Even though it is displayed here as being handled by Tensor Parallelism—and the diagrams for TP in the Attention Block and MLP Block are explained without Dropout but most LLMs have a dropout layer that needs to be addressed along with LayerNorm. The dropouts within a head computation are easily handled because each GPU holds a group of heads within it, making it a local operation. However, a dropout operation on the final output is more complex, as it performs dropout on the output computed after the All-Reduce synchronization across all GPUs.

Let's explore how LayerNorm and Dropout are handled.

## Sequence Parallelism

Sequence Parallelism is a parallelism approach which is performed along with Tensor Parallelism to handle orchestration across the components that Tensor Parallelism doesn't cover. LayerNorm, and Dropout require the complete hidden dimension of a vector $x$, not the sequence dimension—whereas in Tensor Parallelism, Row Linear splits the input $x$ along the hidden dimension.
![](Pasted%20image%2020261225090709.png)

Let's consider LayerNorm:

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

where $\mu$ is the mean of $x$ along the hidden dimension, and $\sigma^2$ is the variance calculated along the hidden dimension. 

If $x$ is sharded across the hidden dimension, then each GPU computes the mean and variance for only a shard, and each GPU ends up with a different mean and variance. That is not the standard LayerNorm approach, so $x$ is not sharded across the hidden dimension. It can be sharded across the sequence length instead, as each LayerNorm operation is performed for each token vector independently. If the operation were BatchNorm, it would require the full batch across $x$, but LayerNorm only performs normalization on each vector $x$ across the hidden dimension independently.

Let's consider Dropout. Dropout is an operation which randomly deactivates some neurons so that each neuron can contribute to the model's performance. Without dropout, only certain neurons contribute heavily to the performance while others don't contribute anything significant. When random deactivation turns off a neuron that contributes to the model's performance, to manage the loss, other neurons have to step up and eventually also contribute to the model's performance. The term "neurons" is used to refer to classical neural network terminology, but in practice, dropout sets the activations to zero (and scales the remaining ones) so that a neuron doesn't activate. The Dropout operation is performed along the hidden dimension for each vector—it deactivates elements with probability $p$ along the hidden dimension of each vector.

Let's bring together the working of Tensor Parallelism and Sequence Parallelism in a Transformer Block:
![](Pasted%20image%2020261225110317.png)
$X$, which has a dimension of $(\text{batch size}, \text{sequence length}, \text{hidden dimension})$, is sharded along the sequence length to form $x_1(b, s/2, h)$ and $x_2(b, s/2, h)$ to preserve the hidden dimension, since LayerNorm is computed based on the hidden dimension. After LayerNorm 1, the outputs have to be all-gathered because the Attention mechanism (which performs Column Linear) requires the complete $x$, so an All-Gather operation is performed across GPUs, resulting in $X(b, s, h)$. After Column Linear, Row Linear is performed, which results in the partial context vector outputs on each GPU. Here is the important difference: in naive TP, because Dropout is duplicated on each GPU and the MLP block requires the complete $x$, a full **All-Reduce** (Reduce-Scatter + All-Gather) is performed right after Attention so that every GPU holds the complete $X$. In TP + SP, however, Dropout is distributed across GPUs—so instead of running the full `All-Reduce`, **only the first phase (Reduce-Scatter)** is performed after Attention. This leaves each GPU with the summed, sequence-sharded context vector $(b, s/2, h)$, on which Dropout is performed directly with the same output shape. The residual connection doesn't need any dimension change because the input to LayerNorm 1 and the output of Dropout share the same shape $(b, s/2, h)$.

Now, the MLP block requires the complete $x$, but LayerNorm 2 sits before the MLP block. So the same sequence-sharded $x(b, s/2, h)$ is passed directly to LayerNorm 2. Once LayerNorm 2 is done, the **second phase (All-Gather)** of Attention's split `All-Reduce` is completed here, reconstructing the complete $X(b, s, h)$ for the MLP block. The MLP block then performs Column Linear and Row Linear, producing partial outputs of shape $(b, s, h)$ on each GPU.

Likewise, the All-Reduce for the MLP block is split in the exact same way: the **first phase (Reduce-Scatter)** is performed right after the MLP block so each GPU holds the sequence-sharded outputs $x_1$ and $x_2$ of shape $(b, s/2, h)$. Dropout is performed on this sequence-sharded $x$ and passed straight into the **next block's LayerNorm 1**, after which the **second phase (All-Gather)** completes right before the next Attention block. In total, the Tensor + Sequence Parallelism approach splits the two `All-Reduce` operations per Transformer block across the block boundaries without adding any extra communication.



**References:**
- [The Ultra-Scale Playbook - a Hugging Face Space by nanotron](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=tensor_parallelism)
- [Tensor Parallelism (TP) in Transformers](https://huggingface.co/blog/qgallouedec/tp)






