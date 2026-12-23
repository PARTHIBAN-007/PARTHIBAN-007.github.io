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

$$A \times B = \begin{bmatrix} \cdots & a_1 & \cdots \\ \cdots & a_2 & \cdots \\ \cdots & a_3 & \cdots \\ \cdots & a_4 & \cdots \end{bmatrix} \times \begin{bmatrix} \vdots & \vdots & \vdots & \vdots \\ b_1 & b_2 & b_3 & b_4 \\ \vdots & \vdots & \vdots & \vdots \end{bmatrix} = C$$

The first row of matrix $C$ is simply the dot product of matrix $A$'s first row ($a_1$) with each column of matrix $B$ ($b_1, b_2, \dots$). Similarly, the second row of $C$ is the dot product of matrix $A$'s second row ($a_2$) with each column of matrix $B$.

If we look at the individual columns of matrix $C$, the first column uses $b_1$ as the common component and each row of $A$ ($a_1, a_2, \dots$) as the changing component. In other words, it is the dot product of each row of $A$ with the first column of $B$.

From these observations, a matrix multiplication result $C$ can be computed by splitting either the **columns** of matrix $B$ or the **rows** of matrix $B$. Because matrix multiplication follows the rule that **the number of columns in the first matrix ($A$) must match the number of rows in the second matrix ($B$)**:

- When we split matrix $B$ across its **columns**, each column slice stays complete from top to bottom—so we still need **all** of matrix $A$ to compute the full dot product for those columns.
- When we split matrix $B$ across its **rows**, we cut right through the inner dimension where the dot product happens—so we must also split matrix $A$ across its **columns** to keep the dimensions matching.

In ML, the input activations $X$ (our matrix $A$) are multiplied by the weight matrix $W$ (our matrix $B$) to produce the output $Y$. Let's see how we can process this multiplication independently across columns or rows of the weight matrix and still get the exact same result as a single, direct matrix multiplication.
#### Column Linear

In Column Linear, the columns of the output matrix $Y$ are computed independently. From our matrix multiplication fundamentals, to produce individual columns of $Y$, we split the **columns of the second matrix** (our weight matrix $W$):
![](Pasted%20image%2020261223214409.png)

In this setup, the input matrix $X$ is **replicated** across GPUs while $W$ is split vertically into column shards ($W_0$ and $W_1$). Each GPU multiplies the full $X$ by its assigned column shard of $W$ to produce a complete column of the output ($Y_0$ and $Y_1$). Because each shard already holds a finished column of $Y$, reconstructing the final matrix is simply a matter of concatenating them side-by-side.

Now let's connect this to the collective communication primitives: **Broadcast**, **All-Gather**, and **All-Reduce**.

As a quick refresher, an **All-Reduce** operation consists of **Reduce-Scatter** followed by **All-Gather**:

- In **Reduce-Scatter**, results are split into chunks, transferred across all GPUs, and summed so that each GPU holds the sum of its assigned chunk (for example, GPU 1 holds the sum of chunk 1 across all GPUs, and GPU 2 holds the sum of chunk 2 across all GPUs).
- In **All-Gather**, the results from individual GPUs are gathered together so that all GPUs end up with the complete tensor.

In Column Linear, the operations used are **Broadcast** and **All-Gather**: since every GPU needs the full input $X$ to multiply against its column shard of $W$, $X$ is **broadcasted** to all GPUs. Once each GPU computes its column(s) of $Y$, an **All-Gather** concatenates those columns into the complete output matrix $Y$.
#### Row Linear

Now let's look at Row Linear. If we tried to get independent rows of $Y$ by only splitting the rows of $X$ and keeping all of $W$, we wouldn't be splitting the model weights at all—that would just be Data Parallelism. In Tensor Parallelism, our goal is to shard the **weight matrix $W$** across its **rows**.

Referring back to the dot product rule, the number of columns in $X$ must match the number of rows in $W$. Splitting $W$ horizontally across its rows cuts right through the middle of each dot product:
![](Pasted%20image%2020261223214749.png)

Because each GPU only holds a row slice of $W$, it does not need all of $X$—it only needs the matching column slice of $X$. That is why in Row Linear, **both** matrices are split:

- **Weight matrix $W$** is split across its **rows** ($W_0$ and $W_1$).
- **Input matrix $X$** is split across its **columns** ($X_0$ and $X_1$).

When each GPU multiplies its slice of $X$ by its slice of $W$ ($Y_0 = X_0 \times W_0$ and $Y_1 = X_1 \times W_1$), the result is not a complete row or column of $Y$, but a **partial sum** of every element in $Y$.

To reconstruct the final result, we cannot stitch these matrices side-by-side with an All-Gather. Instead, we add the partial results element-by-element across GPUs:
$$Y = Y_0 + Y_1$$
This is where **All-Reduce** comes in: it sums the partial results from every GPU so that the final output $Y$ matches the exact result of a direct matrix multiplication.




