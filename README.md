# 🎮 2048 AI: Search, Evolution, Supervised & Reinforcement Learning

Four ways to teach an AI to play **2048**, compared side by side on the same game engine.
Course team project (3 members) at **Beijing Institute of Technology**, 2026.

| Approach | Idea |
|---|---|
| **Expectimax search** | Look 3 moves ahead and score boards with a hand-crafted heuristic (empty cells, monotonicity, smoothness, corner bonus). |
| **Evolutionary computation** | Evolve the heuristic's weights instead of tuning them by hand. |
| **Supervised learning** | Train an MLP to imitate the search agent's moves from a generated dataset. |
| **Reinforcement learning** | Double DQN with a target network and replay buffer, plus a distillation loss from the supervised "teacher" model. |

There's also a **browser demo** (`web_demo/`) where you can watch the AI play.

---

## 📊 Results

| Agent | Avg score | Best score | Reached 2048 |
|---|---:|---:|---:|
| Expectimax heuristic search | 9,720 | 28,172 | 8% of games |
| Double DQN + teacher distillation | 8,980 | **34,328** | 3.4% of games |
| Supervised MLP | 4,733 | 23,280 | 1% of games |

*Numbers come from `result/sl_results.json` and `result/final_results.txt`.*

**Takeaways**
- The search agent is the most consistent player, because looking ahead pays off a lot in 2048.
- The RL agent learned from the teacher but went beyond it: it got the **highest single score**.
- Imitation alone gets only about half the teacher's average score, since the network never sees what happens after its own mistakes.

---

## 🧠 How the RL agent works

- **State:** each of the 16 cells is one-hot encoded over 16 tile values, giving a 256-dimensional input.
- **Network:** a 4-layer MLP (256 → 512 → 256 → 128 → 4) with BatchNorm and Dropout.
- **Learning:** Double DQN (γ = 0.99), Huber loss, a replay buffer, and a target network synced every 2,000 steps.
- **Teacher distillation:** a cross-entropy loss toward the supervised model's move, with its weight decaying over training. This keeps early exploration from collapsing.

```
loss = 0.02 · L_Huber(Q, target) + w_teacher · CE(student, teacher_move)
```

---

## 📁 Project structure

```
2048AI_Project/
├── game_engine.py / game2048.py / env_2048.py   # game logic + RL environment
├── evolutionary_computation.py / evolve.py      # expectimax + weight evolution
├── generate_dataset.py                          # build imitation dataset
├── supervised_learning.py                       # train / evaluate MLP
├── training_2048.py                             # Double DQN training + evaluation
├── models/                                      # trained weights (.pth / .pt)
├── result/                                      # metrics and best weights
└── web_demo/                                    # play in the browser
```

---

## 🚀 Run it

```bash
pip install -r requirements.txt          # numpy, pandas, torch, matplotlib, scikit-learn, tqdm

python evolutionary_computation.py --games 20 --depth 3   # search agent
python evolve.py                                          # evolve heuristic weights
python generate_dataset.py && python supervised_learning.py
python supervised_learning.py --eval-only
python training_2048.py                                   # RL training + evaluation
```

**Web demo:** open `web_demo/index.html` in a browser. No server is needed.

---

## 🛠️ Tech
Python · PyTorch · NumPy · Pandas · JavaScript (web demo)
