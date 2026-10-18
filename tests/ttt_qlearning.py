from games.tictactoe import TicTacToe
from rl.qlearning import QLearningAgent
from games.minimax import MinimaxAgent

def play(game, player1, player2):
    game.reset()

    players = [player1, player2]
    letters = ['X', 'O']
    previous = [None, None]

    turn = 0

    while True:
        player = players[turn]
        letter = letters[turn]
        state = tuple(game.board)

        if isinstance(player, QLearningAgent):
            player.add_state(state, game.available_moves())

            if previous[turn] is not None:
                old_state, old_action = previous[turn]
                player.update(old_state, old_action, 0, state)
                previous[turn] = None

        if isinstance(player, QLearningAgent):
            action = player.policy(state)
        else:
            action = player.policy(state, letter)

        if isinstance(player, QLearningAgent):
            previous[turn] = (state, action)

        game.make_move(action, letter)

        if game.current_winner or not game.empty_squares():
            winner = game.current_winner

            for i, p in enumerate(players):
                if isinstance(p, QLearningAgent):
                    if previous[i] is not None:
                        old_state, old_action = previous[i]

                        if winner is None:
                            reward = 0
                        elif winner == letters[i]:
                            reward = 1
                        else:
                            reward = -1

                        p.update(old_state, old_action, reward, None)

            return winner if winner else "Draw"

        turn = 1 - turn

Player1 = QLearningAgent(
    learning_rate=0.1,
    discount_factor=0.95,
    epsilon=1.0
)

# Player1.load("models/qlearning_agent.json")
Player2 = QLearningAgent(
    learning_rate=0.1,
    discount_factor=0.95,
    epsilon=1.0
)

# Player2 = MinimaxAgent()

draws = 0
player1_wins = 0
player2_wins = 0

episodes = 500000

for episode in range(episodes):
    # Decay epsilon smoothly
    epsilon = 1.0 * (0.05 ** (2 *episode / episodes))

    Player1.epsilon = epsilon

    if episode % 2 == 0:
        winner = play(TicTacToe(), Player1, Player2)
    else:
        winner = play(TicTacToe(), Player2, Player1)

    if winner == "Draw":
        draws += 1
    elif winner == "X":
        player1_wins += 1
    else:
        player2_wins += 1

    if (episode + 1) % 10000 == 0:
        print(
            f"Game {episode + 1}: "
            f"X wins: {player1_wins}, "
            f"O wins: {player2_wins}, "
            f"Draws: {draws}, "
            f"Epsilon: {epsilon:.3f}"
        )

Player1.save("models/qlearning_agent.json")