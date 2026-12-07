# Reinforcement learning

I use Proximal Policy Optimization (PPO) from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) to train a walking controller. [train_rl.py](../train_rl.py) sets up training, and [simulation.py](../simulation.py) displays the trained model.

Stable-Baselines3 provides PPO and its neural network controller. Its built-in `model.learn()` runs the training loop and updates the network. The training script connects it to the CARL simulation, selects gravity, and saves models and scores. This network is separate from the one in [genetic_controller.py](../genetic_controller.py), which I use for the genetic algorithm.

## How PPO works

PPO teaches a controller through practice and feedback. The controller (a POLICY in this case) is a neural network that decides what to do from what it senses. For this robot, it takes 24 sensor readings, including tilt, leg positions, and ground distances, and chooses four motor commands as output.

1. **Practice:** The robot tries motor commands in the simulation. During training, its choices include some randomness so it can try different movements.
2. **Get feedback:** Each step gives the robot a reward. Moving forward earns points; tilting, using motor power, and falling can lower the score. The robot also receives new sensor readings for its next decision.
3. **Judge the actions:** PPO estimates which actions led to better or worse results than expected. It considers later rewards too (THINKING INTO FUTURE -> think like a good chess player), so an action can get credit for helping the robot move forward afterward.
4. **Update the controller:** PPO uses gradient-based optimization to change the network's weights, making promising actions more likely and less helpful ones less likely. It limits the incentive for large changes so the controller doesn't change too suddenly.
5. **Repeat:** The robot practices with the updated controller and PPO learns from the new results.

Unlike the genetic algorithm, which tests a population of different controllers and breeds the better ones, PPO improves a controller using feedback from its own practice. Think of this like one intelligent robot being born into the world and growing up and learning, rather than a controller being selected through the natural selection of many generations of naive robots. Both use the same sensor readings, motor commands, gravity settings, and simulation rewards, but their neural networks have different structures.

After some robots stalled before the finish, I reduced the motor penalty and added a bonus for finishing quickly. Both PPO and the genetic algorithm use the same changes; see [physics simulation rewards](physics-sim.md#rewards).

## Rewards and settings

PPO learns from the rewards returned at each simulation step. The [BipedalWalker code](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/bipedal_walker.py) supplies the original rewards; I made the reward changes in `WalkingRewards` in [simulation.py](../simulation.py).

### BipedalWalker defaults

The simulator first calculates a progress value using the robot's horizontal position and body tilt:

```text
progress = 130 × position / 30 − 5 × |tilt|
step reward = change in progress − motor cost
```

Here, `30` is the simulator's default scale and `|tilt|` is the size of the body angle, regardless of direction. Moving forward increases progress, while leaning further decreases it. The step reward uses the **change** in progress since the previous step.

The default motor cost is `0.028 × (|motor 1| + |motor 2| + |motor 3| + |motor 4|)`, with each motor's magnitude capped at 1. On a fall, the simulator sets that step's reward to **−100** and ends the run. Crossing the finish line ends the run but has no separate default bonus.

### Reward changes

Some robots stopped moving and reached the time limit. I lowered the motor cost and added a bonus to encourage them to keep moving and finish quickly. The Earth and Moon PPO runs used the same final settings, saved as `finish-and-speed-v1`. The genetic algorithm uses these rules too.

| Reward component | BipedalWalker default | Final setting |
| --- | --- | --- |
| Forward movement | About 4.33 points per meter of forward progress | Same |
| Body tilt | 5 points per radian of tilt in the progress formula. Leaning farther lowers the step reward. | Same |
| Motor use | Subtract 0.028 × the sum of the four motor command magnitudes per step | Subtract 0.007 × the same sum per step, keeping 25% of the original cost |
| Fall | Set that step's reward to −100 and end the run | Same |
| Finish | No separate bonus | Add 100 points for crossing the finish line |
| Finish speed | No separate bonus | Add 0.1 point for each step left out of 1,600, with a minimum speed bonus of 0 |

Each motor command magnitude is capped at 1 for the cost calculation. The finish line is about 84 meters from the start under both Earth and Moon gravity. Finishing in 1,000 steps earns a total bonus of 160 points. Falling or timing out earns no finish or speed bonus.

### PPO training settings

I choose the planet and use seed `42`. By default, I train for **1,000,000 steps**, collect **2,048 steps** between PPO updates, and save and evaluate every **20,480 steps**. Stable-Baselines3 supplies PPO and its other settings, including a **0.0003 learning rate** and **0.2 clip range**. The learning rate controls the size of weight adjustments; clipping helps discourage overly large policy changes.

## Train and watch

Run `python train_rl.py --planet Earth` or `python train_rl.py --planet Moon`. The default is one million simulation steps; use `--steps 20480` for a shorter run. PPO collects 2,048 steps at a time, so it rounds up to finish the current batch.

Each run has its own folder in `runs/`. It contains the final model, settings, training episode rewards, and checkpoints and evaluation scores every 20,480 steps. Each evaluation tests the controller once and saves the best evaluated model. Load a saved model with `python simulation.py --ppo` followed by its .zip file path. Training and the checks during training use terrain seed `42`. The separate [held-out evaluation](evals.md) uses new course seeds.
