
import numpy as np
import matplotlib.pyplot as plt
import os



episodes = 10

avg_delays = []
avg_rewards = []

for ep in range(episodes):

    print(f"Running Episode {ep+1}")

    # Run simulation
    os.system("python controller.py")

    # Load current results
    ppo_delays = np.load("ns-3.40/results/ppo_delays.npy")
    ppo_rewards = np.load("ns-3.40/results/ppo_rewards.npy")

    # Store averages
    avg_delays.append(np.mean(ppo_delays))
    avg_rewards.append(np.mean(ppo_rewards))

# Convert
avg_delays = np.array(avg_delays)
avg_rewards = np.array(avg_rewards)



window =3

smooth_delays = np.convolve(
    avg_delays,
    np.ones(window)/window,
    mode='valid'
)

smooth_rewards = np.convolve(
    avg_rewards,
    np.ones(window)/window,
    mode='valid'
)



plt.figure(figsize=(10,5))

plt.plot(
    range(len(smooth_delays)),
    smooth_delays,
    marker='o',
    label="PPO Average Delay"
)

plt.title("PPO Delay Convergence")
plt.xlabel("Training Episodes")
plt.ylabel("Average Delay")
plt.grid()
plt.legend()

plt.savefig(
    "ns-3.40/results/real_ppo_delay_convergence.png",
    dpi=300
)

plt.show()


plt.figure(figsize=(10,5))

plt.plot(
    range(len(smooth_rewards)),
    smooth_rewards,
    marker='o',
    label="PPO Reward"
)

plt.title("PPO Reward Improvement")
plt.xlabel("Training Episodes")
plt.ylabel("Average Reward")
plt.grid()
plt.legend()

plt.savefig(
    "ns-3.40/results/real_ppo_reward_convergence.png",
    dpi=300
)

plt.show()