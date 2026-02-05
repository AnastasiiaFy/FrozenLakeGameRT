# FrozenLake Q-Learning Game

Цей проєкт створений як домашнє завданн для **Winter School: A European approach to Data Governence 2026** . Він реалізує гру **FrozenLake** з використанням **Q-Learning**, де агент навчається знаходити шлях до мети на карті 4×4.
---
![Зображення поля гри](/game_example.png)
---

## Використані технології та бібліотеки

- **Python 3.10+**  
- **Gymnasium** – середовище для Reinforcement Learning (FrozenLake-v1)  
- **NumPy** – для створення та оновлення Q-таблиці  
- **Matplotlib** – для побудови графіків навчання агента  
- **tqdm** – створення прогрес-бар під час тренування  
- **random, time, os, datetime** – допоміжні стандартні бібліотеки  

---

## Як запустити?
1. Встановити залежності:
```
pip install gymnasium numpy matplotlib tqdm
```
2. Запустити гру та тренування:
```
python frozen_lake_game.py
```
3. Натискати ENTER для:
- перегляду гри непідготовленого агента
- запуску тренування
- перегляду гри тренованого агента
