---
title: "RL: Policy Optimization Methods"
description: Policy Optimization Methods (TRPO, PPO, GRPO)
category: RL
date: 2026-12-07
---
Reinforcement Learning **drives** the post-training of Large Language Models (LLMs), aligning their responses with human preferences and reasoning goals. Across the multi-stage LLM training pipeline, techniques like Reinforcement Learning from Human Feedback (RLHF) paired with policy optimization algorithms such as PPO and GRPO **enable models to** reason effectively and align with human preferences.

Before getting into modern policy optimization techniques (TRPO, PPO, GRPO), let's refresh the RL fundamentals with basic terminologies and then dive deeper into the math of modern policy optimization techniques.

Reinforcement Learning is a branch of Machine Learning that was often overlooked in the past. Generally, Machine Learning is classified into Supervised Learning, Unsupervised Learning, and Reinforcement Learning:
- **Supervised Learning** - Learning a mapping from inputs to outputs using labeled training data (e.g., classification and regression).
- **Unsupervised Learning** - Discovering hidden patterns, structures, or groupings in unlabeled data (e.g., clustering and dimensionality reduction).
- **Reinforcement Learning** - Learning optimal sequential decisions through trial-and-error interactions with an environment to maximize cumulative rewards.

Let's look at the definition of Reinforcement Learning:

> _"Reinforcement learning problems involve learning what to do—how to map situations to actions—so as to maximize a numerical reward signal."_

It is a crystal-clear definition of RL by **Richard S. Sutton and Andrew G. Barto** (in _Reinforcement Learning: An Introduction_). Let's look deep into this definition to understand it better and appreciate the depth in it.

# RL Foundations
For explaining the RL terminologies, let's consider **AlphaGo**, an RL model developed by Google DeepMind for the game of Go.

**Environment:**
Environment refers to the world or system where a Reinforcement Learning process takes place. In the case of AlphaGo, the Go game itself (the board and its rules) is considered the environment.

**Agent:**
The agent is the entity that performs actions in the RL environment based on the current state of the environment. The model that plays the moves in that Go game is considered the agent.

**Policy:**
A policy is the function (or strategy) that defines what action to perform in a given situation. It specifies rules like: if you are in state $s_t$, perform action $a_t$ (or outputs a probability distribution over possible actions).

**Reward:**
A reward is the immediate numerical signal provided by the environment based on the action taken by the agent. If the performed action is a good one, the environment rewards the agent with a positive signal, and if the performed action is a poor one, the environment might penalize the agent with zero or negative rewards.

In the game of Go, passing or making a passive move that allows the opponent to gain territory and win the game is a bad move, so that sequence of actions is penalized with a negative reward at the end of the game.

In Supervised Learning, reducing the loss function is the primary objective so that the model performs better. In terms of Reinforcement Learning, maximizing the cumulative numerical reward signal is the primary objective so that the agent performs better.

**Value Function:**
The Value Function estimates the cumulative reward that the agent will achieve in the long run starting from a given state. While an immediate reward signal only evaluates the current step—which can feel like a greedy approach—an ordinary step with a low immediate reward may lead to a much higher reward by the end of the episode.

**Example:** In the game of cricket, a player might have an average of 35 in the league matches, but the captain has faith in the player and keeps him in the playing XI for all the matches. In the playoffs, Player X scores crucial runs and hits a century in the final, leading the team to victory. Even though Player X didn't perform well in the league matches, the captain's faith in Player X brings the World Cup to the team. That long-term assessment is the **Value Function**: it doesn't just judge the immediate step; it looks ahead to the future outcome and evaluates the long-term worth of keeping that player in the lineup.

Now you can build a mental model where the Go game is the environment because the RL model AlphaGo performs actions in it, moves are evaluated based on whether they increase or decrease the chance of winning, and the value function estimates the long-term cumulative outcome rather than just the immediate reward.

Let's look at the following image, which illustrates the RL loop:
![](Pasted%20image%2020261206115603.png)

## Markov Property
A state signal that represents the overall state of the environment without requiring past history is said to have the Markov Property.

A typical state signal transition is written as:
$$P(R_{t+1}=r, S_{t+1}=s' \mid S_0, A_0, S_1, A_1, \dots, S_{t-1}, A_{t-1}, S_t, A_t)$$
The Markov Property states that:
$$P(R_{t+1}=r, S_{t+1}=s' \mid S_0, A_0, \dots, S_t, A_t) = P(R_{t+1}=r, S_{t+1}=s' \mid S_t, A_t)$$
Let's consider the following examples:
- Carrom - Satisfies the Markov Property
- Chess - Satisfies the Markov Property 
- Poker - Does not satisfy the Markov Property

In the game of Chess, the current state (configuration) provides complete information about the available chess pieces and the board, so it satisfies the Markov Property.
In the game of Poker, the card information is not completely visible; it needs past history (such as betting patterns and previously seen cards) to estimate the environment completely, so it does not satisfy the Markov Property.
## Markov Decision Process
A Reinforcement Learning task that satisfies the Markov Property is called a Markov Decision Process (MDP).
## Value Function
Let's understand the notations and types of Value Functions.
### State Value Function:
The State Value Function considers the current state $s$, and from that state, if it follows the policy $\pi$, it calculates the expected return of the state. It doesn't care about which specific action is performed from the state. It provides a weighted average over all actions performed in the state $s_t$.

$$V_{\pi}(s) = \mathbb{E}_{\pi}[G_t | S_t = s]$$

Where $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots$ (Return)

Immediate reward is more important than the future rewards. So $\gamma$ is used to provide more importance to immediate rewards than future rewards.

$V_{\pi}(s)$ can be written as,

$$V_{\pi}(s) = \mathbb{E}_{\pi}\left[\sum_{k=0}^{\infty} \gamma^k r_{t+k+1} \;\middle\vert{}\; S_t = s\right]$$
### Action Value Function:
The Action Value Function considers the current state $s$ and provides the expected return based on which available action is performed in the state $s_t$. The Action Value Function provides the expected return based on the chosen action.
$$Q_{\pi}(s, a) = \mathbb{E}_{\pi}[G_t \mid S_t = s, A_t = a]$$

$$Q_{\pi}(s, a) = \mathbb{E}_{\pi}\left[\sum_{k=0}^{\infty} \gamma^k r_{t+k+1} \;\middle\vert{}\; S_t = s, A_t = a\right]$$

In traditional methods or in a smaller state space, the Value Function and the Policy Function can be represented in a tabular form by mentioning that for a particular state (or state-action pair), there is a corresponding value or action. But as the state space grows larger, representing the value function and policy function in a table becomes a complex task or impractical.

Let's consider the game of chess: the total number of states can be around $10^{40}$ to $10^{50}$ (with the game-tree complexity around $10^{120}$), which is not a viable solution to store in a Tabular Method. Approximation Methods are used to map the state or state-action space into a parameterized representation instead of a table.

## Approximation Methods
Neural Networks are used to capture the representation of the value function in terms of weights. If the state, or the state with an action, is passed to the neural network, it will then give the corresponding estimated Value Function.

Value Function Approximation uses gradient descent to minimize the difference between the true (or target) value function and the predicted value function.

Like the Value Function, Policy Functions are also approximated using a Neural Network.

As the state space grows larger, the functions are directly represented using neural networks, which are also called approximation methods, meaning there is no actual conversion from tabular data to neural networks. In large state spaces, there is no tabular representation to begin with because of the size of the state space.

Mostly, Value Functions and Policy Functions use approximation because of the large state space. The Reward Signal is mostly defined beforehand while defining the goal and environment. In some rare cases, it is trained using neural networks (such as in Inverse Reinforcement Learning or RLHF), and after training, it is frozen.

# Policy Optimization
Policy optimization methods aim to improve the agent's policy to maximize the expected cumulative rewards.

## Policy Gradient Theorem

The Policy Gradient Theorem provides a mathematical way to calculate the gradient of expected cumulative rewards with respect to the policy parameters $\theta$. Unlike supervised learning—where we use **gradient descent** to minimize a loss function—Reinforcement Learning aims to maximize the expected return $J(\theta)$. Therefore, we use **gradient ascent** to push the policy parameters in the direction that increases expected rewards:

$$\theta_{t+1} = \theta_t + \alpha \nabla_\theta J(\theta_t)$$
Where $\alpha$ is the learning rate and $\nabla_\theta J(\theta)$ is the policy gradient.

Across timesteps $t$, the Policy Gradient Theorem gives us an analytical form for this gradient:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t) \right]$$

$$\nabla_\theta \log \pi_\theta(a_t \mid s_t) = \frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}$$
> Here is a simple note on Dynamic Programming, Monte Carlo, and Temporal Difference to better understand the following policy gradient methods:
> Dynamic Programming: Updates the value/policy across all states using full knowledge of the environment's dynamics.
> Monte Carlo: Doesn't need environment dynamics. It learns from experience and updates the policy after a complete episode.
> Temporal Difference: A combination of Dynamic Programming and Monte Carlo. It doesn't need environment dynamics and updates estimates after each step (bootstrapping).

A complete section can be dedicated to these techniques, but for now, simply focus on the update-timing difference between Monte Carlo (end of episode) and Temporal Difference (each step).

## REINFORCE
REINFORCE uses the Policy Gradient Theorem to optimize the policy by adjusting the policy parameters using the cumulative rewards (return) from the environment. It follows a Monte Carlo approach, meaning it collects a complete episode before updating the policy parameters.

Instead of estimating the Action-Value Function $Q^{\pi_\theta}(s_t, a_t)$ with a separate model, REINFORCE directly substitutes it with the actual sampled return $G_t$ observed from timestep $t$ until the end of the episode, giving the gradient estimate:

$$\nabla_\theta J(\theta) \approx G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

Using **gradient ascent**, the policy parameters $\theta$ are updated at step $t$ according to the parameter update rule:

$$\theta_{t+1} = \theta_t + \alpha G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

Where $\alpha$ is the learning rate, $G_t$ is the discounted return from step $t$, and $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ is the log-derivative (score function) of the policy.

## REINFORCE with Baseline
Because REINFORCE updates the policy using full episode returns ($G_t$), the gradient estimates can vary widely across trajectories, introducing high variance. To reduce this variance without introducing bias, it subtracts a state-value baseline $V(s_t)$ from the complete episode return $G_t$.

$$\theta_{t+1} = \theta_t + \alpha \left( G_t - V(s_t) \right) \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
## Actor Critic Methods
Actor Critic methods are a Policy Method which uses the REINFORCE with Baseline concept and uses Temporal Difference immediate rewards instead of Monte Carlo cumulative expected return, as Actor Critic Method follows a Temporal Difference Approach and updates the policy after each step. It also bootstraps by estimating the future rewards in the immediate reward calculation. The estimation approach adds bias as the estimation may not be correct.
$$\theta_{t+1} \leftarrow \theta_{t} + \alpha_\theta \left( r_{t+1} + \gamma V_\psi(s_{t+1}) - V_\psi(s_t) \right) \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

Actor refers to the policy ($\pi_\theta$) and the critic refers to the value function ($V_\psi$). So the actor performs and the critic is used to evaluate the performance of the actor.

## Generalized Advantage Estimation(GAE)
Generalized Advantage Estimation uses the advantage function and balances the variance and bias of REINFORCE with Baseline and Actor Critic methods.
### Advantage Function
Advantage Function defines how much better taking a specific action $a_t$ is compared to the average action of the policy $\pi_\theta$ in state $s_t$.

$$A^{\pi_\theta}(s_t,a_t) = Q^{\pi_\theta}(s_t,a_t) - V^{\pi_\theta}(s_t)$$
$Q^{\pi_\theta}$ - Value of taking specific action $a_t$ and following the policy  
$V^{\pi_\theta}$ - Average value of the policy in state $s_t$  

If $Q^{\pi_\theta}(s_t,a_t) > V^{\pi_\theta}(s_t)$ then taking action $a_t$ is better than the policy's average; otherwise, it is worse.

>REINFORCE with Baseline and Actor Critic methods' introduction of cumulative rewards and immediate rewards are a kind of Advantage Estimation using the baseline $V(s_t)$. But at that point in time, Advantage Estimation was not standardized. So REINFORCE with Baseline, Actor Critic, and GAE use the advantage function.


$$A^{\pi_\theta}(a_t, s_t) = Q^{\pi_\theta}(a_t, s_t) - V^{\pi_\theta}(s_t)$$
$$Q^{\pi_\theta}(a_t, s_t) = \mathbb{E} \left[ r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots \right]$$
$$\begin{aligned} Q^{\pi_\theta}(a_t, s_t) &= \mathbb{E} [ r_t + \gamma \left( r_{t+1} + \gamma r_{t+2} + \dots \right) ] \\ &=   r_t + \gamma \, \mathbb{E} \left[ r_{t+1} + \gamma r_{t+2} + \dots \right]  \\ &=  r_t + \gamma V^{\pi_\theta}(s_{t+1})  \end{aligned}$$
$$A^{\pi_\theta}(a_t, s_t) \approx r_t + \gamma V^{\pi_\theta}(s_{t+1}) - V^{\pi_\theta}(s_t)$$

Defining this 1-step temporal difference (TD) error at step $t$ as $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$, **Generalized Advantage Estimation (GAE)** takes an exponentially-weighted sum of future TD errors using $\lambda \in [0, 1]$ to control the bias–variance tradeoff:

$$A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V$$

Where $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$.

## TRPO
In Trust Region Policy Optimization (TRPO), the algorithm uses trajectories sampled from the old policy through **importance sampling** to evaluate and optimize the new policy. It prevents destructively large changes in the updated policy by using second-order optimization (conjugate gradient with Fisher information) and a hard KL-divergence constraint to restrict the change in policy behavior. Specifically, it optimizes a **surrogate objective function**, where the "Trust Region" refers to the hard constraint that keeps policy updates within a safe, trusted neighborhood of the old policy:

$$L^{TRPO}(\theta) = \hat{\mathbb{E}}_t \left[ \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} A^{\theta_{\text{old}}}(s_t, a_t) \right]$$

$$\text{subject to } \bar{D}_{KL}^{\rho}(\theta_{\text{old}}, \theta) \le \delta$$

Here, $\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ is the probability ratio $r_t(\theta)$, which measures how much the new policy differs from the old policy for a given action.

Meanwhile, $A^{\theta_{\text{old}}}(s_t, a_t)$ is the **Advantage Function**, which tells us how much better taking action $a_t$ is compared to the average value of state $s_t$ ($A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$). If the action performs better than average ($A > 0$), optimizing the surrogate objective via **gradient ascent** increases the probability ratio $r_t(\theta)$, making that action more likely under the new policy. Conversely, if the action performs worse than average ($A < 0$), gradient ascent reduces the probability ratio $r_t(\theta)$, making that action less likely.

In practice, TRPO often estimates this advantage using **Generalized Advantage Estimation (GAE)**:

$$A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V$$

Where the temporal difference (TD) error $\delta_t^V$ at any step $t$ is:

$$\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$$

## PPO
Proximal Policy Optimization (PPO) is a policy optimization algorithm introduced by OpenAI in 2017 that powers modern reasoning and alignment pipelines (including OpenAI's reasoning models). It inherits the core trust-region intuition of TRPO but replaces the expensive second-order optimization and hard KL constraint with a first-order **clipping strategy**. Instead of enforcing a strict constraint boundary, PPO restricts policy updates by clipping the probability ratio within a narrow range $[1-\epsilon, 1+\epsilon]$:

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]$$

Here is how the clipping mechanism controls the update:

- **If $A_t > 0$ (good action):** The objective rewards increasing $r_t(\theta)$, but caps (clips) the incentive once $r_t(\theta)$ exceeds $1+\epsilon$, preventing overly greedy updates.
- **If $A_t < 0$ (bad action):** The objective penalizes the action by pushing $r_t(\theta)$ downward, but clips the penalty once $r_t(\theta)$ drops below $1-\epsilon$.
- **The $\min$ operator:** Takes the pessimistic (lower) bound between the unclipped and clipped terms, preventing the policy from making destructively large updates in a single step.

## GRPO
Group Relative Policy Optimization (GRPO) is a policy optimization algorithm introduced by DeepSeek. It builds directly upon PPO to make reinforcement learning far more efficient for LLM reasoning.

To understand why GRPO is an improvement, let's first look at how standard PPO is implemented for LLMs. In a typical PPO setup, you have a frozen reference LLM (to compute KL penalties), the active policy LLM (whose weights are being updated), a reward model, and a **Critic (Value) Network**—a separate neural network roughly the same size as the LLM itself—used to estimate token-level values for GAE.

In GRPO, this massive **Critic (Value) Network is completely removed**. Instead of relying on a learned value function to estimate a baseline, GRPO samples a group of $G$ candidate responses $\{o_1, o_2, \dots, o_G\}$ from the old policy for each prompt $q$, scores each complete response, and computes the advantage relative to the group's average performance. Dropping the critic network cuts memory and compute overhead nearly in half.

Look at the GRPO objective function—it retains the core PPO clipped surrogate structure, but replaces token-level GAE with group-normalized outcome rewards (often scored by rule-based verifiers such as code compilers or math checkers) and adds an explicit KL penalty against the reference policy $\pi_{\text{ref}}$:

$$J_{GRPO}(\theta) = \mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O \mid q)} \left[ \frac{1}{G} \sum_{i=1}^G \min\left( r_i(\theta) A_i, \text{clip}(r_i(\theta), 1-\epsilon, 1+\epsilon) A_i \right) - \beta D_{KL}(\pi_\theta \parallel \pi_{\text{ref}}) \right]$$

Now look at the new group-relative advantage function $A_i$, which normalizes each response's reward $r_i$ using the mea and standard deviation of the entire group:

$$A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\})}$$

At first glance, the GRPO equation looks like a giant formula. However, once you see how it flows step by step from policy gradients, TRPO's importance ratio, and PPO's clipping—simply swapping out the critic network for group-level normalization and adding a KL penalty—the intuition becomes crystal clear.

Together, PPO and GRPO turn raw pretrained LLMs into capable reasoning systems—not by changing the model's architecture, but by guiding its behavior through structured feedback. 


**References**:
1. [Vizuara - Reasoning LLMs from Scratch](https://youtube.com/playlist?list=PLPTV0NXA_ZSijcbUrRZHm6BrdinLuelPs&si=qM7t1_IAyVw7YI6a)
2. [Julia Turc - Reinforcement Learning](https://youtube.com/playlist?list=PL4bm2lr9UVG2EFRlZ7_kzp6yiJdsOikfe&si=rFjAzUTiGJVAnKzx)


