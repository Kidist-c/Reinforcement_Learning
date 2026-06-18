import numpy as np
import matplotlib.pyplot as plt


slippery_rewards = np.load(
    "results/slippery_rewards.npy"
)

nonslippery_rewards = np.load(
    "results/nonslippery_rewards.npy"
)


def moving_average(data, window=100):

    return np.convolve(
        data,
        np.ones(window) / window,
        mode="valid"
    )


slippery_ma = moving_average(
    slippery_rewards,
    window=100
)

nonslippery_ma = moving_average(
    nonslippery_rewards,
    window=100
)


plt.figure(figsize=(10, 6))

plt.plot(
    nonslippery_ma,
    label="Non-Slippery"
)

plt.plot(
    slippery_ma,
    label="Slippery"
)

plt.xlabel("Episodes")
plt.ylabel("Average Reward (100-Episode Moving Average)")
plt.title("FrozenLake Q-Learning Learning Curves")
plt.legend()
plt.grid(True)

plt.savefig(
    "learning_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()