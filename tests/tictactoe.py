import random

from games.tictactoe import TicTacToe
from rl.policy_iteration import PolicyIteration


def get_state(game):
    return tuple(game.board)


def choose_action(agent, state, actions, epsilon):
    """Epsilon-greedy action selection."""

    agent.add_state(state, actions)

    if random.random() < epsilon:
        return random.choice(actions)

    # Only trust estimated values for visited actions.
    visited = [
        a for a in actions
        if agent.sa_counts[state, a] > 0
    ]

    if not visited:
        return random.choice(actions)

    # Explore ties randomly.
    best_value = max(
        agent.action_value(state, a)
        for a in visited
    )

    best_actions = [
        a for a in visited
        if abs(agent.action_value(state, a) - best_value) < 1e-10
    ]

    return random.choice(best_actions)


def play_episode(agent_x, agent_o, epsilon):
    game = TicTacToe()

    agents = {
        "X": agent_x,
        "O": agent_o
    }

    # Each agent's most recent action, awaiting its outcome.
    pending = {
        "X": None,
        "O": None
    }

    current_player = "X"

    while True:
        agent = agents[current_player]

        state = get_state(game)
        actions = game.available_moves()

        # Finish the transition from this player's previous turn.
        # The opponent has now made its response.
        if pending[current_player] is not None:
            old_state, old_action = pending[current_player]

            agent.observe(
                old_state,
                old_action,
                0.0,
                state,
                actions
            )

        # Choose a move.
        action = choose_action(
            agent, state, actions, epsilon
        )

        pending[current_player] = (state, action)

        game.make_move(action, current_player)

        # Check whether the game is over.
        if game.current_winner is not None:
            winner = game.current_winner
            break

        if not game.empty_squares():
            winner = None
            break

        # Switch players.
        current_player = "O" if current_player == "X" else "X"

    # Record terminal outcomes for both agents.
    terminal_state = get_state(game)

    for letter, agent in agents.items():
        if pending[letter] is None:
            continue

        old_state, old_action = pending[letter]

        if winner is None:
            reward = 0.0
        elif winner == letter:
            reward = 1.0
        else:
            reward = -1.0

        agent.observe(
            old_state,
            old_action,
            reward,
            terminal_state,
            []
        )

    return winner


def train_self_play(
    episodes=10000,
    update_interval=200,
    epsilon_start=1.0,
    epsilon_end=0.1
):
    agent_x = PolicyIteration(discount_factor=0.9)
    agent_o = PolicyIteration(discount_factor=0.9)

    results = {"X": 0, "O": 0, "Draw": 0}

    for episode in range(1, episodes + 1):

        # Linearly decrease exploration.
        progress = (episode - 1) / max(1, episodes - 1)
        epsilon = epsilon_start + progress * (
            epsilon_end - epsilon_start
        )

        winner = play_episode(agent_x, agent_o, epsilon)

        if winner is None:
            results["Draw"] += 1
        else:
            results[winner] += 1

        # Improve both policies periodically.
        if episode % update_interval == 0:
            agent_x.train()
            agent_o.train()

            print(
                f"Episode {episode} | "
                f"X: {results['X']} | "
                f"O: {results['O']} | "
                f"Draw: {results['Draw']} | "
                f"epsilon: {epsilon:.3f}"
            )

            results = {"X": 0, "O": 0, "Draw": 0}

    return agent_x, agent_o


if __name__ == "__main__":
    agent_x, agent_o = train_self_play()