---
tags: [ml, viva, assignment-5, reinforcement-learning]
---
# Assignment 5 — RL Viva: 20 Important Questions

**1. What is Reinforcement Learning (RL)?**  
RL is a type of machine learning where an **agent** learns by interacting with an **environment**. It takes actions, receives rewards or penalties, and tries to maximize its total long-term reward.

**2. Give a real-life example of RL.**  
A robot learns to reach a destination: it receives a reward for reaching it and penalties for collisions or taking too long. Through repeated attempts, it learns a better route.

**3. What are the main components of RL?**  
- **Agent:** the learner or decision-maker, such as a robot.
- **Environment:** the world in which the agent acts, such as a room.
- **State:** the current situation, such as the robot's position.
- **Action:** a choice, such as moving left or right.
- **Reward:** feedback received after an action.
- **Policy:** the strategy for choosing actions in each state.

**4. How does RL work?**  
The agent observes a state → takes an action → receives a reward and the next state → updates its knowledge. This repeats over many attempts until it learns a useful policy.

**5. What is an environment?**  
The environment is the system the agent interacts with. It responds to the agent's actions by providing the next state and reward. In this assignment, Mountain Car, roulette and the graph are environments.

**6. What is a state? How many states are there in RL?**  
A state represents the current situation of the agent. There is **no fixed number of states**; it depends on the problem. The graph has one state per node. Mountain Car has continuous position and velocity, but the notebook divides them into 24 bins each for its Q-table, giving **24 × 24 = 576 possible state bins**. Roulette uses one state in this implementation.

**7. What are the different types of RL? Give an example of each.**  
- **Positive reinforcement:** Add something desirable to encourage a behavior. Example: give a robot a reward when it reaches its goal.
- **Negative reinforcement:** Remove something unpleasant to encourage a behavior. Example: stop an alarm when a robot leaves a restricted area.

Negative reinforcement is not the same as punishment: punishment aims to reduce a behavior. RL algorithms are also commonly classified as **model-based** (plan using a model of the environment) or **model-free** (learn from experience, as in Q-learning).

**8. What are exploration and exploitation?**  
**Exploration** means trying actions to discover their effects. **Exploitation** means choosing the action currently believed to be best. The agent needs to balance both.

**9. What is epsilon-greedy?**  
With probability **ε (epsilon)**, the agent chooses a random action for exploration; otherwise, it chooses an action with the highest estimated Q-value. In the notebook, epsilon decreases during training, with a minimum of 0.05.

**10. What are a reward, policy and episode?**  
A **reward** is numerical feedback after an action. A **policy** is the agent's rule for choosing actions. An **episode** is one complete attempt, from resetting the environment until the goal or a time limit is reached.

**11. What is a Q-table?**  
A Q-table stores a **Q-value** for each state–action pair. A Q-value estimates the long-term reward from taking an action in a state. The agent can choose the action with the highest Q-value.

| State | Move left | Move right |
|---|---:|---:|
| A | 2 | 5 |

At state A, the greedy choice is **right**, because 5 is higher than 2.

**12. What is Q-learning?**  
Q-learning is a model-free RL algorithm that learns Q-values from experience. After each action, it updates the old Q-value using the reward and the best estimated value of the next state:

`New Q = Old Q + α × [reward + γ × best next Q − Old Q]`

Here **α** is the learning rate and **γ** is the discount factor. For a terminal state, the future-value term is zero.

**13. What are learning rate and discount factor?**  
The **learning rate (α)** controls how much a new experience changes the old Q-value. The **discount factor (γ)** controls how much future rewards matter compared with immediate rewards. The notebook uses α = 0.2 for tabular Q-learning and γ = 0.99.

**14. What is Deep RL and what is DQN?**  
**Deep RL** combines RL with neural networks. A **Deep Q-Network (DQN)** uses a neural network to estimate Q-values instead of keeping a separate table entry for every state–action pair. This can handle large or continuous state inputs more easily, though it needs more computation and tuning.

**15. What is the difference between Q-learning and DQN in this assignment?**  
Tabular Q-learning stores Q-values in a dictionary and divides Mountain Car's continuous state into bins. DQN uses a NumPy neural network to estimate Q-values from state features. DQN is not automatically better; compare their actual results.

**16. What are experience replay and a target network?**  
**Experience replay** stores past transitions and samples batches from them to train DQN. A **target network** is a periodically updated copy of the network used to calculate training targets. Both help make learning more stable.

**17. Explain Mountain Car in your assignment.**  
The car must reach the top of a hill. Its state is **position and velocity**; its actions are **push left, no push, and push right**. It receives **−1 per step**, so reaching the goal faster gives a better return. The car must build momentum by moving back and forth.

**18. Explain roulette and the graph problem in your assignment.**  
In **roulette**, the agent chooses red or black; it gets +1 for a win and −1 for a loss. The simulated spins are independent, and either color has an expected reward of **−1/37**, so RL cannot reliably beat the game. Every spin ends the episode, so the notebook's roulette completion rate is **not** its win rate.

In the **graph**, a node is a state, choosing the next node is an action, and the reward is the negative edge cost. The provided graph's shortest path is `0 → 1 → 2 → 3 → 4`, with cost **7**. The notebook compares Q-learning and DQN using reward, completion rate, time and the resulting path. Because it discounts future rewards, its objective does not always exactly match minimum total path cost.

**19. What is Gym? Did you use it?**  
**OpenAI Gym** is a Python toolkit that provides standard environments and an interface for testing RL algorithms. Gymnasium is its maintained successor. This notebook **does not use Gym**: it implements its own environment classes and a NumPy DQN. Its custom `reset()` starts an episode, and `step()` applies an action and returns the next state, reward and whether the task ended.

**20. What are the advantages and limitations of RL?**  
**Advantages:** It learns from experience, handles sequential decisions, and considers long-term rewards without needing a correct action label for every state.  
**Limitations:** It may need many attempts, training can be slow, exploration can be costly, and a poorly designed reward can lead to unwanted behavior.
