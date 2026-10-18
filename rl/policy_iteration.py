from collections import defaultdict


class PolicyIteration:
    def __init__(self, discount_factor=0.9):
        self.states = set()
        self.actions = {}

        self.values = {}
        self.policy = {}

        self.sa_counts = defaultdict(int)
        self.sas_counts = defaultdict(int)
        self.reward_sums = defaultdict(float)

        self.discount_factor = discount_factor

    def add_state(self, state, actions):
        if state not in self.states:
            self.states.add(state)
            self.actions[state] = list(actions)
            self.values[state] = 0.0
            self.policy[state] = actions[0] if actions else None

    def observe(self, state, action, reward, next_state,
                next_actions):
        """Record an observed transition."""

        self.add_state(next_state, next_actions)

        self.sa_counts[state, action] += 1
        self.sas_counts[state, action, next_state] += 1
        self.reward_sums[state, action, next_state] += reward

    def transition_probability(self, state, action, next_state):
        count = self.sa_counts[state, action]

        if count == 0:
            return 0.0

        return self.sas_counts[state, action, next_state] / count

    def expected_reward(self, state, action, next_state):
        count = self.sas_counts[state, action, next_state]

        if count == 0:
            return 0.0

        return self.reward_sums[state, action, next_state] / count

    def action_value(self, state, action):
        count = self.sa_counts[state, action]

        if count == 0:
            return 0.0

        value = 0.0

        for (s, a, next_state), n in self.sas_counts.items():
            if s != state or a != action or n == 0:
                continue

            prob = n / count

            reward = self.expected_reward(
                state, action, next_state
            )

            value += prob * (
                reward
                + self.discount_factor * self.values[next_state]
            )

        return value

    def update_values(self, tolerance=1e-6):
        """Evaluate the current policy until convergence."""

        while True:
            delta = 0.0

            for state in self.states:
                action = self.policy[state]

                if action is None:
                    continue

                old_value = self.values[state]
                self.values[state] = self.action_value(
                    state, action
                )

                delta = max(
                    delta,
                    abs(old_value - self.values[state])
                )

            if delta < tolerance:
                break

    def update_policy(self):
        """Improve the policy greedily."""

        stable = True

        for state in self.states:
            actions = self.actions[state]

            if not actions:
                continue

            old_action = self.policy[state]

            best_action = max(
                actions,
                key=lambda a: self.action_value(state, a)
            )

            self.policy[state] = best_action

            if best_action != old_action:
                stable = False

        return stable

    def train(self, tolerance=1e-6):
        """Run policy iteration on the estimated MDP."""

        while True:
            self.update_values(tolerance)

            if self.update_policy():
                break

        return self.policy

    def get_action(self, state):
        return self.policy[state]