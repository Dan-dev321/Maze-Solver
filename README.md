# Maze Solver: a Q-learning lab

An agent learns to find its way through a maze by trial and error, using **Q-learning**, a classic reinforcement learning method. You draw the maze, tune the learning settings, and watch it figure out the shortest route.

**▶ Try it in your browser: https://dan-dev321.github.io/Maze-Solver/**

![Screenshot of the maze lab](docs/screenshot.png)

## What it does

The agent is never shown the maze. It only knows which square it's on, and it keeps a table (the **Q table**) of how good each of its 4 moves seems from each square. Every move earns a reward:

| Event | Reward |
|---|---|
| Step onto the goal | +100 (the episode ends) |
| Normal step | −1 |
| Bump into a wall or the edge | −5 (the agent stays put) |

After each move it nudges that table entry towards "the reward I just got + 0.9 × the best value from where I landed". Over hundreds of attempts, the good values spread backwards from the goal, and following the biggest number in each square traces out the shortest route.

The page includes a full **"How Q-learning works"** reference, with the update rule, a worked example and an explanation of the numbers on the grid.

## How to open it

You don't need to install anything. Use any of these:

- **Online:** open the link above.
- **Download:** on this page click **Code → Download ZIP**, unzip it, and double-click `index.html`. It opens in your browser and works offline.
- **Clone:**
  ```bash
  git clone https://github.com/Dan-dev321/Maze-Solver.git
  ```
  Then open `index.html`.

## How to use it

1. **Build a maze.** With the **Wall** tool, click or drag on the grid to draw or erase walls. Use the **Start** and **Goal** tools to move the green and orange squares. **Random maze** makes a new solvable maze.
2. **Train.**
   - **▶ Train (live)** animates learning. Watch the blue (high values) spread out from the goal.
   - **Train instantly** does all the episodes at once.
   - Set **Live speed** to *Watch steps* to follow the agent move by move.
3. **Read the results.**
   - The **red dots** are the route the agent has learned: always taking its best move, with no randomness.
   - **Hover over a square** to see its 4 Q values.
   - The **chart** shows steps per episode falling towards the dashed "shortest possible" line.
4. **Experiment.** Change the settings and train again. **Run comparison** trains 20 agents that explore and 20 that don't, and compares how they do.

Editing the maze or changing its size resets everything the agent has learned, because the old values would describe a different maze.

### Settings

| Setting | Default | What it does |
|---|---|---|
| Height, Width | 10 × 10 | Size of the grid (2 to 40) |
| Wall density | 25% | How full the "Random maze" button makes the grid |
| Alpha α | 0.1 | Learning rate: how far each update moves an estimate towards its target |
| Gamma γ | 0.9 | Discount: a reward k steps away is worth γᵏ now, so shorter routes are preferred |
| Epsilon ε (start) | 1.0 | Probability of a random move at the start of training |
| ε decay | 0.99 | ε is multiplied by this after every episode |
| ε minimum | 0.05 | ε never drops below this, unless it started at 0 |
| Reach goal / Each step / Hit wall | +100 / −1 / −5 | The rewards |
| Episodes | 500 | Number of attempts from start to goal |
| Max steps / episode | 200 | An attempt is cut off after this many moves |

### Keyboard shortcuts

| Key | Action |
|---|---|
| `L` | Train live |
| `T` | Train instantly |
| `C` | Run comparison |
| `V` / `N` / `A` | Toggle value colours, numbers, best-move arrows |
| `Esc` | Stop training |

### Things to try

- Set **ε (start) to 0** and compare with 1.0. The reference explains why the result is surprising.
- Set **γ to 0.5**. The values far from the goal shrink almost to nothing.
- Set the **step reward to 0**. Does the agent still prefer short routes? (Hint: γ.)
- Build a maze with a long dead end next to the goal and see whether the agent gets lured in.
- Cut **episodes to 50** and see whether it still finds the shortest route.

## Desktop version (Python)

`maze_builder.py` is the original version, built with pygame. It uses the same algorithm and default settings.

```bash
pip install -r requirements.txt
python maze_builder.py
```

| Control | Action |
|---|---|
| Click a square | Toggle a wall (also selects the square) |
| `Shift` + `S` / `Shift` + `G` | Make the selected square the start / goal |
| `L` | Train live, animated |
| `T` | Train instantly, with ε = 0 (the `epsilon` value at the top of the file), and print the route |
| `C` | Compare ε = 1.0 against ε = 0 over 20 runs (printed in the terminal) |
| `V` / `N` | Toggle value colours / numbers |

## Files

| File | What it is |
|---|---|
| `index.html` | The browser version: a single self-contained file, no dependencies |
| `maze_builder.py` | The pygame desktop version |
| `requirements.txt` | Python dependencies for the desktop version |
| `docs/screenshot.png` | The screenshot above |
