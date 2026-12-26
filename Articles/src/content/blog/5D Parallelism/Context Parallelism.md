---
title: Context Parallelism
description: Context Parallelism(Ring Attention)
category: 5D Parallelism
date: 2026-12-25
---

The context window of large language models is increasing—it has grown from thousands to millions. That is a huge improvement, but increasing the context size directly relates to the attention mechanism, as it involves $N^2$ computation. Let's explore how the context window is influenced by the attention mechanism and how Context Parallelism orchestrates multiple GPUs to handle the context window.

> Blog series on 5D Parallelism is written based on the [Hugging Face Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)


Context Parallelism is a specialized parallelism approach specifically designed for the attention mechanism. It distributes the computation across multiple GPUs by splitting the sequence length dimension so the model can handle longer context windows without running out of memory.

> Ignore the multiple heads for now. Let's consider the number of heads is 1 for easier illustration. The same mechanism can be extended for multiple heads, but for now ignore multiple heads.

Let's get into the attention mechanism computation to understand how the context window size relates to the computation.

Let's consider an input $x$ which is `(sequence length, hidden dimension)`. $W_q, W_k, W_v$ have the same dimension and typically have `(hidden dimension, hidden dimension)`, which results in the Query, Key, and Value matrices, and the resultant dimension is `(sequence length, hidden dimension)`. Attention scores are computed by multiplying the Query and Key transpose, then it is transformed into attention weights which is `(sequence length, sequence length)`. The attention weights are multiplied with the Value matrix to produce the context vector `(sequence length, hidden dimension)`.

Let's consider the $Q$, $K$, and $V$ matrices which have the sequence length in them. If the sequence length grows, these matrices also grow. If the context window grows, the attention scores are in fact the bigger one, as its dimension itself is `(sequence length, sequence length)`. If the context window is a smaller number, the $Q$, $K$, $V$, and attention scores are all smaller matrices; if it grows in terms of millions, the matrices grow in terms of $N^2$. Growing the context window directly relates to the attention mechanism because every token in the context window has to be compared with every other token, which results in higher computation and even more importantly high consumption of memory.

The attention mechanism tensors have to be distributed across GPUs, and it needs an efficient approach.

![](Pasted%20image%2020261225181911.png)

Let's look at the attention scores which are computed from the Query and Key transpose, where the first row is computed by using the first row of Query and all the values of $K$, as it contains $q_1$ as a constant across columns and $k$ as the changing factor. The second row of the attention score is computed by the second row of $q$ and all the values of $K$. It implies that the multiplication operation can be performed by sharding the $Q$ matrix into individual rows and still computing the attention matrix. Yes, it is the same approach of sharding across GPUs like tensor parallelism—unlike it, it doesn't shard the weights, but it shards the components which are needed.

So each GPU holds the shards of $Q$, which is $Q_i$, and the Keys are multiplied with each $Q_i$ to generate the $A_i$. To get the complete attention scores: $A = [Q_1 K^T, Q_2 K^T]$.

The $Q$ matrix can be sharded across GPUs, but the memory consumption for the Key and Value matrices still exists. It is not sharded. Why? Let's look at the attention mechanism formula:

$$\text{Attention scores} = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) * V$$
In the attention weight, the softmax is computed for each row.

Softmax activation is applied on the attention scores to convert the weights into probabilities:

$$\text{Softmax}(x) = \frac{e^{x_i}}{\sum_{i=0}^{n}{e^{x_i}}}$$
The softmax operation converts the attention scores `(sequence length, sequence length)` into probabilities, which is performed along each row. For each row in the softmax operation, the numerator only requires the row's individual value, but the denominator requires the complete row's value as it is the normalizing constant.

Since we cannot avoid the denominator needing the whole row, we need a way to compute the Key and Value multiplications in pieces as well. By sharding the Key and Value matrices just like we sharded the Query matrix, we can rearrange the attention scores formula step by step to make this possible:

We start with the $Q$-sharded attention output (ignoring the softmax denominator for a moment to focus on the numerator):
$$A_i = \exp(Q_i K^T) \cdot V$$
Next, we split the Key matrix into $B_{KV}$ chunks and expand the multiplication of $Q_i$ against each Key chunk:
$$A_i = \exp\left(\left[Q_i K_1^T, \dots, Q_i K_{B_{KV}}^T\right]\right) \cdot V$$
Because $\exp$ is applied element-wise, it moves inside the brackets to each individual chunk:
$$A_i = \left[\exp(Q_i K_1^T), \dots, \exp(Q_i K_{B_{KV}}^T)\right] \cdot V$$
Then we rewrite the Value matrix as a column vector of matching shards ($V_1, \dots, V_{B_{KV}}$):
$$A_i = \left[\exp(Q_i K_1^T), \dots, \exp(Q_i K_{B_{KV}}^T)\right] \cdot \begin{bmatrix} V_1 \\ \vdots \\ V_{B_{KV}} \end{bmatrix}$$
Now, multiplying the row of $\exp$ chunks with the column of Value shards turns the matrix multiplication into a summation placed outside:
$$A_i = \sum_{j=1}^{B_{KV}} \exp(Q_i K_j^T) \cdot V_j$$

This rearranged form is suitable so that the Keys and Values can be sharded across GPUs.

If there are 4 GPUs in the system and the number of chunks/shards is 4 then the memory of each GPUs is only 1/4th of query, key and value when comparing with storing all Query, Key and Value in a single GPU which scales efficiently with longer context window.

#### Online Softmax
As each row of attention scores is computed over a set of iterations on the same GPU, the sum of the exponential values for the softmax denominator also has to be calculated. Since we only see one $(K_j, V_j)$ shard at a time, we cannot compute the entire denominator at once. Instead, after calculating a chunk's exponential values, the running sum is updated incrementally. So each GPU holds a cumulative sum variable ($l_i$) along with its Query, Key, and Value shards:

$$l_i^{\text{new}} = l_i^{\text{old}} + \sum_{k} \exp(x_k)$$

Once all iterations are complete, this cumulative sum gives us the exact normalizing constant needed for the softmax denominator.

#### Safe Softmax
Softmax involves exponential operations, which can quickly scale values up and lead to numerical overflow (out-of-bounds errors / `inf`). To fix this, the softmax operation on $x$ is performed by subtracting the maximum value of the row ($m = \max(x)$) before taking the exponential, which keeps all exponents $\le 0$ and prevents overflow without changing the final probabilities:

$$\text{SafeSoftmax}(x_i) = \frac{\exp(x_i - m)}{\sum_{j} \exp(x_j - m)}$$

In **Online Softmax**, since we don't know the global maximum in advance, each GPU also tracks a running maximum ($m_i$) and rescales its previous cumulative sum ($l_i$) whenever a new chunk has a larger maximum ($m_i^{\text{new}} = \max(m_i^{\text{old}}, m_{\text{chunk}})$):

$$l_i^{\text{new}} = l_i^{\text{old}} \cdot \exp(m_i^{\text{old}} - m_i^{\text{new}}) + \sum_{k} \exp(x_k - m_i^{\text{new}})$$

Let's explore how the sharded Q,K and V will be used to compute the attention scores.
### Ring Attention
Let's consider $x$ with a sequence length of 4. Since $x$ has sequence length 4, the number of rows in $Q$, $K$, and $V$ is 4, as the dimensions are `(sequence length, hidden dimension)`. So there are 4 rows of $Q$ and 4 GPUs in the system, meaning each GPU can be allocated a shard of $Q$ with 1 row each. When the sequence length grows, the shard size will change, and it also changes with respect to the number of GPUs in the system.

> Note: Don't assume Q1 as the first head's Q. Typically Q1 refers to first head but here $Q_i$ is referred as the row of Q.

**Iteration 1:**
![](Pasted%20image%2020261225182022.png)
Initially, all the GPUs are allocated a shard of $Q$, along with their respective Key and Value shards: GPU 1 holds $Q_1, K_1, V_1$, GPU 2 holds $Q_2, K_2, V_2$, GPU 3 holds $Q_3, K_3, V_3$, and GPU 4 holds $Q_4, K_4, V_4$.


- GPU 1 multiplies Q1 and K1 to get the attention score of token 1 with respect to token 1, takes its exponent with safe softmax, and multiplies it by V1.
- GPU 2 multiplies Q2 and K2 to get the attention score of token 2 with respect to token 2, takes its exponent with safe softmax, and multiplies it by V2.
- GPU 3 multiplies Q3 and K3 to get the attention score of token 3 with respect to token 3, takes its exponent with safe softmax, and multiplies it by V3.
- GPU 4 multiplies Q4 and K4 to get the attention score of token 4 with respect to token 4, takes its exponent with safe softmax, and multiplies it by V4.

Along with this partial result, each GPU updates its running sum and running maximum using online softmax. Now, as the GPUs are arranged in a ring order, each GPU sends its current Key and Value shard to the next GPU on the right (GPU 1 to GPU 2, GPU 2 to GPU 3, GPU 3 to GPU 4, and GPU 4 to GPU 1) and receives a new shard from the GPU on the left.

**Iteration 2:**
![](Pasted%20image%2020261225182051.png)
Now, GPU 1 receives $K_4$ and $V_4$ from GPU 4, GPU 2 receives $K_1$ and $V_1$ from GPU 1, GPU 3 receives $K_2$ and $V_2$ from GPU 2, and GPU 4 receives $K_3$ and $V_3$ from GPU 3.
- GPU 1 multiplies Q1 and K4 to get the attention score of token 1 with respect to token 4, takes its exponent, multiplies it by V4, and adds it to its running sum.
- GPU 2 multiplies Q2 and K1 to get the attention score of token 2 with respect to token 1, takes its exponent, multiplies it by V1, and adds it to its running sum.
- GPU 3 multiplies Q3 and K2 to get the attention score of token 3 with respect to token 2, takes its exponent, multiplies it by V2, and adds it to its running sum.
- GPU 4 multiplies Q4 and K3 to get the attention score of token 4 with respect to token 3, takes its exponent, multiplies it by V3, and adds it to its running sum.
Now the GPUs send their current $(K_i, V_i)$ shard to the next GPU in the ring and receive the next shard from the previous GPU.

**Iteration 3:**
![](Pasted%20image%2020261225182115.png)
Now, GPU 1 receives $K_3$ and $V_3$ from GPU 4, GPU 2 receives $K_4$ and $V_4$ from GPU 1, GPU 3 receives $K_1$ and $V_1$ from GPU 2, and GPU 4 receives $K_2$ and $V_2$ from GPU 3.

- GPU 1 multiplies Q1 and K3 to get the attention score of token 1 with respect to token 3, takes its exponent, multiplies it by V3, and adds it to its running sum.
- GPU 2 multiplies Q2 and K4 to get the attention score of token 2 with respect to token 4, takes its exponent, multiplies it by V4, and adds it to its running sum.
- GPU 3 multiplies Q3 and K1 to get the attention score of token 3 with respect to token 1, takes its exponent, multiplies it by V1, and adds it to its running sum.
- GPU 4 multiplies Q4 and K2 to get the attention score of token 4 with respect to token 2, takes its exponent, multiplies it by V2, and adds it to its running sum.

Now the GPUs send their current $(K_i, V_i)$ shard to the next GPU in the ring and receive the next shard from the previous GPU.

**Iteration 4:**
![](Pasted%20image%2020261225182140.png)
Now, GPU 1 receives $K_2$ and $V_2$ from GPU 4, GPU 2 receives $K_3$ and $V_3$ from GPU 1, GPU 3 receives $K_4$ and $V_4$ from GPU 2, and GPU 4 receives $K_1$ and $V_1$ from GPU 3.

- GPU 1 multiplies Q1 and K2 to get the attention score of token 1 with respect to token 2, takes its exponent, multiplies it by V2, and adds it to its running sum.
- GPU 2 multiplies Q2 and K3 to get the attention score of token 2 with respect to token 3, takes its exponent, multiplies it by V3, and adds it to its running sum.
- GPU 3 multiplies Q3 and K4 to get the attention score of token 3 with respect to token 4, takes its exponent, multiplies it by V4, and adds it to its running sum.
- GPU 4 multiplies Q4 and K1 to get the attention score of token 4 with respect to token 1, takes its exponent, multiplies it by V1, and adds it to its running sum.

Now the attention score is calculated for all the tokens in the sequence. Finally, each GPU divides its accumulated output row by its running sum (the normalizing constant) across the hidden dimension to get the final context vector for its shard.

Here, the shard size of $Q$ is defined based on the sequence length and the number of GPUs. If the sequence length is 8 (with 4 GPUs), then each GPU will have two rows of $Q$, but the number of iterations is still the same as the number of GPUs. It doesn't change.

Now, let's explore Context Parallelism for multiple heads. Multiple heads in Context Parallelism is an extension of Ring Attention across different heads, but the complexity is abstracted away in the explanation because the notations $1, 2$ are normally used to refer to heads, whereas here they refer to the rows.

Let's assume the context length = 12, number of GPUs = 4, and heads = 6.

Now each GPU will hold 3 rows of Query, Key, and Value across all 6 heads.

Multiple heads don't change anything. Just like a single head, all the heads' values are stored on the same GPU. In Context Parallelism, the sequence length matters more, so it only changes with respect to the sequence length (which changes the shard size) and the number of GPUs in the system.

In Ring Attention, the attention scores are calculated for one token with all other tokens in the sequence. But LLMs have causal attention in their attention mechanism, so a token in the $i$-th position can only compute its attention score with respect to all the tokens from 1 to the $i$-th token—not after $i$ (where $i < n$).

Each $i$-th token computes only the tokens up to $i$, then the Ring Attention computation for a sequence length of 16 will be like:
![](Pasted%20image%2020261226110125.png)

GPU 1, which is allocated with $Q_1, Q_2, Q_3,$ and $Q_4$, will calculate the attention score for the first four tokens in the sequence (only up to range 4 because of masking). Meanwhile, GPU 4, which is allocated with $Q_{13}, Q_{14}, Q_{15},$ and $Q_{16}$, computes the attention score of token 13 with respect to all the tokens up to 13, and token 16 with respect to all 16 tokens. Because of this, GPU 1 doesn't perform any heavy compute since it is allocated with the initial shard of $Q$ in the sequence. As the shards are allocated in order, the higher the GPU order, the higher the compute and memory—which implies that GPU 1 is underutilized and GPU 4 is heavily utilized. But the fundamentals of parallelism try to balance the compute, memory, and communication among all the GPUs in the system.
### Zig Zag Ring Attention

Zig Zag Ring Attention is an extension of Ring Attention. Instead of allocating GPUs with the sequential order of shards of $Q$, Zig Zag Ring Attention shards $Q$ and allocates the shards to GPUs in a zig-zag pattern. Let's consider a sequence length of 16:
- GPU 1 - 1, 2, 15,16
- GPU 2 - 3, 4, 13, 14 
- GPU 3 - 5, 6, 11, 12
- GPU 4 - 7,  8, 9, 10

GPU 1 is allocated with the initial tokens 1 and 2, and then with the last tokens in the sequence (15 and 16). GPU 2 is allocated with the next set of tokens after GPU 1 (3 and 4), and the tokens before the last tokens processed by GPU 1 (13 and 14). So it picks the start and the end that are left.
![](Pasted%20image%2020261226102837.png)
Therefore, GPU 1 and GPU 4 have the same workload, where GPU 1 handles 34 (1+2+15+16) and GPU 4 handles 34 (7+8+9+10) attention score computations.

Zig Zag Ring Attention allocates the shards in a zig-zag pattern, which makes sure that all the GPUs have the same kind of workload.

Context Parallelism splits the sequence length across the GPUs in the system, which reduces the memory consumption for Query, Key, and Value on each GPU and uses Ring Attention and Zig Zag Ring Attention to handle the context window across GPUs efficiently.

**References:**
- [The Ultra-Scale Playbook - a Hugging Face Space by nanotron](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=context_parallelism)
- [Ring Attention Explained | Coconut Mode](https://coconut-mode.com/posts/ring-attention/)
- [Context Parallelism](https://huggingface.co/blog/huseinzol05/context-parallelism)