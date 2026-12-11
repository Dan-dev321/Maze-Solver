import random


class Agent:
    name = "SARSA"

    def __init__(self, maze, alpha=0.1, gamma=0.9):
        self.maze = maze
        self.alpha = alpha
        self.gamma = gamma
        self.reset()

    def reset(self):
        self.Q = [[[0.0] * 4 for _ in range(self.maze.cols)] for _ in range(self.maze.rows)]
        self.eps = 0.0
        self.plan = None

    def values(self, state):
        r, c = state
        return self.Q[r][c]

    def epsilon_greedy(self, state, eps):
        if random.random() < eps:
            return random.randrange(4)
        r, c = state
        values = self.Q[r][c]
        best = max(values)
        return random.choice([a for a in range(4) if values [a] == best])

    def choose_action(self, state, eps):
        if self.plan is not None and self.plan[0] == state and self.plan[1] == eps:
            action = self.plan[2]
            self.plan = None
            return action
        self.eps = eps
        return self.epsilon_greedy(state, eps)

    def learn(self, state, action, reward, new_state, done):
        r, c = state
        if done:
            next_value = 0
            self.plan = None
        else:
            next_action = self.epsilon_greedy(new_state, self.eps)
            self.plan = (new_state, self.eps, next_action)
            nr, nc = new_state
            next_value = self.Q[nr][nc][next_action]

        old = self.Q[r][c][action]
        self.Q[r][c][action] = old + self.alpha * (reward + self.gamma *next_value - old)