"""
q_learning.py: a Q-learning agent.

Every learning-technique file (this one, and any you add later, such as
sarsa.py) provides a class called Agent with the same five things, so
maze_builder.py and index.html can use any of them without changes:

    name                                          a label for the web page's "Method" menu
    Agent(maze, alpha=0.1, gamma=0.9)             make a new agent for this maze
    reset()                                       forget everything learned
    choose_action(state, eps)                     pick a move: 0 up, 1 down, 2 left, 3 right
    learn(state, action, reward, new_state, done) improve after one move
    values(state)                                 the 4 numbers to colour and label a square

The agent never looks at the walls. All it uses from the maze is its size.
"""
import random


class Agent:
    name = "Q-learning"

    def __init__(self, maze, alpha=0.1, gamma=0.9):
        self.maze = maze
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.reset()

    def reset(self):
        # 4 numbers per square: how good moving up, down, left, right from (r, c) seems
        self.Q = [[[0.0] * 4 for _ in range(self.maze.cols)] for _ in range(self.maze.rows)]

    def choose_action(self, state, eps):
        if random.random() < eps:
            return random.randrange(4)                # explore: random move

        r, c = state
        values = self.Q[r][c]
        best = max(values)
        best_actions = [a for a in range(4) if values[a] == best]
        return random.choice(best_actions)            # exploit: best known action

    def learn(self, state, action, reward, new_state, done):
        r, c = state
        nr, nc = new_state

        best_next = 0 if done else max(self.Q[nr][nc])    # value of the best move from where we landed
        old = self.Q[r][c][action]
        self.Q[r][c][action] = old + self.alpha * (reward + self.gamma * best_next - old)

    def values(self, state):
        r, c = state
        return self.Q[r][c]
