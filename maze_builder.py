"""
maze_builder.py: the maze (the "world") and the training loop.

This file knows nothing about HOW an agent learns. It works with any agent
object that has the methods described at the top of q_learning.py:
reset(), choose_action(), learn() and values().

    python maze_builder.py      opens the pygame window (as before)
    import maze_builder         gives you the maze and training functions
                                without opening a window (index.html does this)
"""
import random

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # 0 up, 1 down, 2 left, 3 right


# =====================================================================
# The maze
# =====================================================================
class Maze:
    def __init__(self, rows=10, cols=10, start=None, goal=None,
                 reward_goal=100, reward_step=-1, reward_wall=-5):
        self.rows, self.cols = rows, cols
        self.walls = [[0] * cols for _ in range(rows)]   # 1 = wall, 0 = open
        self.start, self.goal = start, goal
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_wall = reward_wall

    def step(self, state, action):
        """Try a move. Returns (new_state, reward, done)."""
        r, c = state
        dr, dc = ACTIONS[action]
        nr, nc = r + dr, c + dc

        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or self.walls[nr][nc] == 1:
            return state, self.reward_wall, False      # bumped: stay put
        if (nr, nc) == self.goal:
            return (nr, nc), self.reward_goal, True
        return (nr, nc), self.reward_step, False

    def shortest_path_length(self):
        """Length of the true shortest route (breadth-first search), or None if there's no route."""
        if self.start is None or self.goal is None:
            return None
        dist = {self.start: 0}
        queue = [self.start]
        for r, c in queue:                 # the queue grows while we loop over it
            if (r, c) == self.goal:
                return dist[(r, c)]
            for dr, dc in ACTIONS:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.rows and 0 <= nc < self.cols
                        and not self.walls[nr][nc] and (nr, nc) not in dist):
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    queue.append((nr, nc))
        return None

    def clear(self):
        self.walls = [[0] * self.cols for _ in range(self.rows)]

    def randomise(self, density, rand=random.random):
        """Fill each square with a wall with probability `density` (0 to 1), keeping a route open."""
        for _attempt in range(500):
            for r in range(self.rows):
                for c in range(self.cols):
                    self.walls[r][c] = 1 if rand() < density else 0
            self._open_start_and_goal()
            if self.shortest_path_length() is not None:
                return
        self.clear()

    def resize(self, rows, cols):
        """Change the size, keeping the walls that still fit."""
        old, old_rows, old_cols = self.walls, self.rows, self.cols
        self.rows, self.cols = rows, cols
        self.walls = [[old[r][c] if r < old_rows and c < old_cols else 0 for c in range(cols)]
                      for r in range(rows)]
        if self.start is None or self.start[0] >= rows or self.start[1] >= cols:
            self.start = (0, 0)
        if self.goal is None or self.goal[0] >= rows or self.goal[1] >= cols:
            self.goal = (rows - 1, cols - 1)
        if self.start == self.goal:
            self.start, self.goal = (0, 0), (rows - 1, cols - 1)
        self._open_start_and_goal()

    def _open_start_and_goal(self):
        for cell in (self.start, self.goal):
            if cell is not None:
                self.walls[cell[0]][cell[1]] = 0


# =====================================================================
# Training: works with any agent
# =====================================================================
def decay(eps, rate=0.99, minimum=0.05):
    """Shrink epsilon after an episode. An agent that starts at 0 stays at 0."""
    return max(0.0 if eps == 0 else minimum, eps * rate)


def take_step(maze, agent, state, eps):
    """One move: choose, move, learn. Returns (new_state, done)."""
    action = agent.choose_action(state, eps)
    new_state, reward, done = maze.step(state, action)
    agent.learn(state, action, reward, new_state, done)
    return new_state, done


def run_episode(maze, agent, eps, max_steps):
    """One attempt from start until the goal or max_steps. Returns (steps taken, reached goal?)."""
    state = maze.start
    for steps in range(1, max_steps + 1):
        state, done = take_step(maze, agent, state, eps)
        if done:
            return steps, True
    return max_steps, False


def best_path(maze, agent):
    """Follow the highest-scoring action from the start, with no randomness."""
    state, path = maze.start, [maze.start]
    for _ in range(max(100, maze.rows * maze.cols)):
        state, _, done = maze.step(state, agent.choose_action(state, 0))
        path.append(state)
        if done:
            break
    return path


def train(maze, agent, episodes, max_steps, eps, eps_decay=0.99, eps_min=0.05, verbose=False):
    """Train from scratch. Returns ([(steps, reached), ...] per episode, final epsilon)."""
    agent.reset()
    log = []
    for _ in range(episodes):
        log.append(run_episode(maze, agent, eps, max_steps))
        eps = decay(eps, eps_decay, eps_min)

    if verbose:
        steps_log = [steps for steps, _reached in log]
        for i in range(0, episodes, 50):
            block = steps_log[i:i + 50]
            print(f"episodes {i:>4}-{i + len(block) - 1:>4}: avg {sum(block) / len(block):6.1f} steps")
    return log, eps


def compare(maze, agent, runs, episodes, max_steps, eps_decay=0.99, eps_min=0.05, starts=(1.0, 0.0)):
    """Train `runs` times for each starting epsilon.
    Returns {start_eps: [route length, or None if the route missed the goal, ...]}."""
    results = {}
    for eps0 in starts:
        lengths = []
        for _ in range(runs):
            train(maze, agent, episodes, max_steps, eps0, eps_decay, eps_min)
            path = best_path(maze, agent)
            lengths.append(len(path) - 1 if path[-1] == maze.goal else None)
        results[eps0] = lengths
    return results


# =====================================================================
# The pygame window. Only runs when you start this file directly.
# =====================================================================
def blend(a, b, t):
    """Mix colour a into colour b. t=0 gives a, t=1 gives b."""
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def run_window():
    import pygame               # imported here so the web page never needs pygame
    import q_learning

    alpha = 0.1     # learning rate
    gamma = 0.9     # discount factor
    epsilon = 0.0   # exploration rate
    episodes = 500
    max_steps = 200
    N = 10
    CELL = 40

    maze = Maze(N, N)
    agent = q_learning.Agent(maze, alpha, gamma)

    training = False
    live_eps = 1.0
    live_ep = 0
    path_cells = []
    show_values = True
    show_numbers = True
    last_clicked = None
    start_prev = 0          # what was under the start/goal before it was placed
    goal_prev = 0

    pygame.init()
    screen = pygame.display.set_mode((N * CELL, N * CELL))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 16)

    def toggle_special(kind):
        nonlocal start_prev, goal_prev
        if last_clicked is None:
            return
        r, c = last_clicked

        if kind == "start":
            if maze.start == (r, c):
                maze.walls[r][c] = start_prev
                maze.start = None
            elif (r, c) != maze.goal:
                if maze.start is not None:
                    maze.walls[maze.start[0]][maze.start[1]] = start_prev
                start_prev = maze.walls[r][c]
                maze.walls[r][c] = 0
                maze.start = (r, c)
        else:
            if maze.goal == (r, c):
                maze.walls[r][c] = goal_prev
                maze.goal = None
            elif (r, c) != maze.start:
                if maze.goal is not None:
                    maze.walls[maze.goal[0]][maze.goal[1]] = goal_prev
                goal_prev = maze.walls[r][c]
                maze.walls[r][c] = 0
                maze.goal = (r, c)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                row, col = y // CELL, x // CELL
                last_clicked = (row, col)
                training = False
                path_cells = []
                agent.reset()
                if (row, col) != maze.start and (row, col) != maze.goal:
                    maze.walls[row][col] = 1 - maze.walls[row][col]

            if event.type == pygame.KEYDOWN:
                if event.mod & pygame.KMOD_SHIFT:
                    if event.key == pygame.K_s:
                        toggle_special("start")
                    elif event.key == pygame.K_g:
                        toggle_special("goal")
                elif maze.start and maze.goal:
                    if event.key == pygame.K_t:
                        train(maze, agent, episodes, max_steps, epsilon, verbose=True)
                        path = best_path(maze, agent)
                        print("Reached goal:", path[-1] == maze.goal, "in", len(path) - 1, "steps")
                        print(path)
                    elif event.key == pygame.K_c:
                        for eps0, lengths in compare(maze, agent, 20, episodes, max_steps).items():
                            found = [l for l in lengths if l is not None]
                            if found:
                                print(f"start_eps={eps0}: solved {len(found)}/{len(lengths)}, "
                                      f"shortest {min(found)}, average {sum(found) / len(found):.1f}")
                            else:
                                print(f"start_eps={eps0}: solved 0/{len(lengths)}")
                    elif event.key == pygame.K_n:
                        show_numbers = not show_numbers
                    elif event.key == pygame.K_l:
                        agent.reset()
                        training = True
                        live_eps = 1.0
                        live_ep = 0
                        path_cells = []

                if event.key == pygame.K_v:
                    show_values = not show_values

        if training and maze.start and maze.goal:
            run_episode(maze, agent, live_eps, max_steps)
            live_eps = decay(live_eps)
            live_ep += 1
            pygame.display.set_caption(f"Episode {live_ep}/{episodes}   epsilon {live_eps:.2f}")
            if live_ep >= episodes:
                training = False
                path_cells = best_path(maze, agent)

        # work out the range of values so we can scale colours
        visited = [max(agent.values((r, c))) for r in range(N) for c in range(N)
                   if maze.walls[r][c] == 0 and any(agent.values((r, c)))]
        lo, hi = (min(visited), max(visited)) if visited else (0.0, 1.0)
        if hi == lo:
            hi = lo + 1

        screen.fill((200, 200, 200))
        for r in range(N):
            for c in range(N):
                values = agent.values((r, c))
                if (r, c) == maze.start:
                    color = (27, 138, 122)
                elif (r, c) == maze.goal:
                    color = (217, 138, 28)
                elif maze.walls[r][c]:
                    color = (30, 40, 50)
                elif show_values and any(values):
                    t = (max(values) - lo) / (hi - lo)       # 0 = worst seen, 1 = best seen
                    color = blend((250, 250, 245), (70, 130, 210), t)
                else:
                    color = (250, 250, 245)
                pygame.draw.rect(screen, color, (c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2))

                if show_numbers and maze.walls[r][c] == 0 and (r, c) != maze.goal and any(values):
                    v = max(values)
                    label = f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"
                    dark_tile = sum(color) / 3 < 140          # pick a readable text colour
                    img = font.render(label, True, (255, 255, 255) if dark_tile else (30, 40, 50))
                    screen.blit(img, img.get_rect(center=(c * CELL + CELL // 2, r * CELL + CELL // 2)))

        for (r, c) in path_cells:                              # learned route
            pygame.draw.circle(screen, (220, 60, 60), (c * CELL + CELL // 2, r * CELL + CELL // 2), 5)

        if last_clicked:
            r, c = last_clicked
            pygame.draw.rect(screen, (220, 60, 60), (c * CELL, r * CELL, CELL, CELL), 3)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    run_window()
