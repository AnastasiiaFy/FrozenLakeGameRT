import gymnasium as gym             # гра та середовище для Reinforcement Learning
import numpy as np                  # обчислення та зберігання Q-таблиці у вигляді 2D-масиву
import random                       # випадковий вибір дій (exploration)
import time                         # pатримка між кроками під час візуалізації агента
import os                           # робота з файловою системою
from datetime import datetime       # створення імені файлу з датою для збереження графіка навчання

import matplotlib                   # побудова графіків
matplotlib.use('Agg')               # режим без графічного вікна (для macOS)
import matplotlib.pyplot as plt

from tqdm import tqdm               # прогрес-бар під час навчання

# =====================
# Configuration
# =====================
ENV_NAME = "FrozenLake-v1"
IS_SLIPPERY = False                 # дії детерміновані (якщо агент каже «вліво», він точно рухається вліво)

TRAIN_EPISODES = 3000
MAX_STEPS = 100

LEARNING_RATE = 0.8                 # наскільки сильно нова інформація впливає на стару
DISCOUNT_RATE = 0.95                # важливість майбутніх нагород (чим ближче до 1, тим більше агент "думає наперед")

EPSILON_START = 1.0                 # початок -> повне exploration (випадкові кроки)
EPSILON_DECAY = 0.999               # перевірені кроки або випадкові (exploitation)
EPSILON_MIN = 0.01                  # агент інколи пробує нові кроки

# =====================
# Save Training Plot
# =====================
def save_plots(rewards):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, color='cyan', alpha=0.3, label='Raw Reward')          # “cирі” реально зароблені за епізод нагороди (0 або 1)

    window_size = 50
    if len(rewards) >= window_size:                                         # усереднює нагороди за всі епізоди -> реальний тренд навчання
        moving_avg = np.convolve(
            rewards,
            np.ones(window_size) / window_size,
            mode='valid'
        )                                                                   
        plt.plot(
            range(window_size - 1, len(rewards)),
            moving_avg,
            color='blue',
            linewidth=2,
            label='Moving Avg (50)'
        )

    plt.title(f"Learning Progress ({ENV_NAME}, slippery={IS_SLIPPERY})")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)

    folder = "rl-methods/experiments"                                       # збереження графіку навчання у папку
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{folder}/frozenlake_qlearning_{timestamp}.png"

    plt.savefig(filename)
    print(f"Metrics saved to {filename}")
    plt.close()

# =====================
# Watch Agent
# =====================
def watch_agent(qtable=None, delay=0.2):
    env = gym.make(
        ENV_NAME,
        render_mode="human",
        is_slippery=IS_SLIPPERY
    )

    state, _ = env.reset()                                                  # початковий стан (число (0–15))
    total_reward = 0

    for _ in range(MAX_STEPS):
        if qtable is None:
            action = env.action_space.sample()                              # випадкова дія (exploration)
        else:
            action = np.argmax(qtable[state])                               # вибір найкращої дії (exploitation)

        new_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        state = new_state
        time.sleep(delay)

        if terminated or truncated:                                         # terminated - мета або яма; truncated - перевищено ліміт кроків
            break

    print(f"🏁 Episode finished. Reward: {total_reward}")
    env.close()

# =====================
# Train Q-Learning (state -> action -> reward -> next_state)
# =====================
def train_agent():
    env = gym.make(
        ENV_NAME,
        render_mode=None,
        is_slippery=IS_SLIPPERY
    )

    state_size = env.observation_space.n                                    # кількість можливих станів (16 станів для карти 4×4)
    action_size = env.action_space.n                                        # кількість можливих дій (4 дії: вгору, вниз, ліво, право)

    qtable = np.zeros((state_size, action_size))                            # таблиця кроків: qtable[s][a] -> наскільки вигідно виконати дію a у стані s
    epsilon = EPSILON_START                                                 # керує балансом дослідження / експлуатації
    rewards_history = []

    print(f"\t------Training on {ENV_NAME} ------")
    print(f"States: {state_size}, Actions: {action_size}")

    for _ in tqdm(range(TRAIN_EPISODES)):
        state, _ = env.reset()
        episode_reward = 0

        for _ in range(MAX_STEPS):
            # спочатку агент рухається більш хаотично, а потім "розумніше"
            if random.random() < epsilon:   
                action = env.action_space.sample()                          # випадкова дія (exploration)
            else:
                action = np.argmax(qtable[state])                           # вибір найкращої дії (exploitation) з набутих знань

            new_state, reward, terminated, truncated, _ = env.step(action)  # виконання дії

            # Оновлення Q-значень у таблиці
            best_future_q = np.max(qtable[new_state])                       # беремо найкращу можливу дію у новому стані new_state
            qtable[state, action] += LEARNING_RATE * (
                reward + DISCOUNT_RATE * best_future_q - qtable[state, action]
            )                                                               # змінюємо оцінку дії для попереднього стану (ми зробили крок і повернулися сказати наскільки він успішний)

            state = new_state
            episode_reward += reward

            if terminated or truncated:
                break

        rewards_history.append(episode_reward)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)                 # зниження exploration - агент більше довіряє знанням

    env.close()
    save_plots(rewards_history)
    return qtable

# =====================
# Main
# =====================
if __name__ == "__main__":

    print("\t------Q-Learning on FrozenLake------")

    input("Press ENTER to watch UNTRAINED agent...")
    watch_agent()

    input("Press ENTER to TRAIN agent...")
    trained_qtable = train_agent()

    while True:
        input("Press ENTER to watch TRAINED agent...")
        watch_agent(trained_qtable)
