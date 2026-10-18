from collections import defaultdict
import json
import random

class QLearningAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, name=None):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon  # Exploration rate
        self.states = set()
        self.actions = defaultdict(list)
        self.Q = {}

    def add_state(self, state, actions):
        if state not in self.states:
            self.states.add(state)
            self.actions[state] = list(actions)

            for action in actions:
                self.Q[state, action] = 0.0

    def update(self, state, action, reward, next_state):
        if next_state is None:
            max_next_Q = 0.0
        else:
            max_next_Q = max(
                (self.Q[next_state, a] for a in self.actions[next_state]),
                default=0.0
            )

        self.Q[state, action] += self.learning_rate * (
            reward
            + self.discount_factor * max_next_Q
            - self.Q[state, action]
        )

    def policy(self, state):
        if state not in self.states or not self.actions[state]:
            raise ValueError("State not found or no available actions for this state.")
        if random.random() < self.epsilon:
            return random.choice(self.actions[state])

        # Choose among equally good actions randomly
        max_q = max(self.Q[state, a] for a in self.actions[state])

        best_actions = [
            a for a in self.actions[state]
            if self.Q[state, a] == max_q
        ]

        return random.choice(best_actions)

    def save(self, filename):
        data = {
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "states": [
                {
                    "state": list(state),
                    "actions": self.actions[state],
                    "q_values": [
                        self.Q[state, action]
                        for action in self.actions[state]
                    ]
                }
                for state in self.states
            ]
        }

        with open(filename, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, filename):
        with open(filename, "r") as f:
            data = json.load(f)

        self.learning_rate = data["learning_rate"]
        self.discount_factor = data["discount_factor"]
        self.epsilon = data["epsilon"]

        self.states = set()
        self.actions = defaultdict(list)
        self.Q = {}

        for entry in data["states"]:
            state = tuple(entry["state"])
            actions = entry["actions"]

            self.add_state(state, actions)

            for action, q_value in zip(
                actions, entry["q_values"]
            ):
                self.Q[state, action] = q_value