from functools import lru_cache

class MinimaxAgent:
    def __init__(self):
        self.table = {}
        self.build_table()

    @staticmethod
    def winner(board):
        lines = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (0, 3, 6), (1, 4, 7), (2, 5, 8),
            (0, 4, 8), (2, 4, 6)
        ]

        for a, b, c in lines:
            if board[a] != " " and board[a] == board[b] == board[c]:
                return board[a]

        return None

    @lru_cache(maxsize=None)
    def solve(self, board, turn):
        winner = self.winner(board)

        if winner == turn:
            return 1
        if winner is not None:
            return -1
        if " " not in board:
            return 0

        next_turn = "O" if turn == "X" else "X"

        best = -2

        for action in range(9):
            if board[action] == " ":
                new_board = list(board)
                new_board[action] = turn

                score = -self.solve(tuple(new_board), next_turn)
                best = max(best, score)

        return best

    def build_table(self):
        def explore(board, turn):
            if self.winner(board) or " " not in board:
                return

            next_turn = "O" if turn == "X" else "X"

            best_action = None
            best_score = -2

            for action in range(9):
                if board[action] == " ":
                    new_board = list(board)
                    new_board[action] = turn
                    new_board = tuple(new_board)

                    score = -self.solve(new_board, next_turn)

                    if score > best_score:
                        best_score = score
                        best_action = action

                    explore(new_board, next_turn)

            self.table[board, turn] = best_action

        explore(tuple(" " for _ in range(9)), "X")

    def policy(self, state, letter):
        return self.table[tuple(state), letter]