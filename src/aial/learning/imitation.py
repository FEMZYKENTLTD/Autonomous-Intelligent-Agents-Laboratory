"""Supervised learning from demonstration with a decision tree (scikit-learn).

A teacher (the goal-based agent) is observed; each decision becomes a labelled
example (features -> action). A decision tree learns condition-action rules from
these examples, which can be read as text. This contrasts with Q-learning:

* supervised learning copies a teacher and needs labelled examples;
* reinforcement learning discovers behaviour from reward alone.

The "guidance" features summarise the teacher's planning (which direction leads
to the nearest room that needs attention). Removing them shows that a tree
cannot reproduce a planning agent from purely local observations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.tree import DecisionTreeClassifier, export_text

from aial.agents.describe import describe_percept
from aial.agents.goal_based import GoalBasedAgent
from aial.agents.model import WorldModel
from aial.core.actions import MOVES, Action, Position, default_label, direction_between
from aial.core.agent import Agent
from aial.core.decision import Candidate, Decision
from aial.core.percept import Percept
from aial.environments.vacuum_world import VacuumScenario
from aial.vacuum.simulation import VacuumSimulation

LOCAL_FEATURES = (
    "dirty_here",
    *(f"blocked_{m.value}" for m in MOVES),
    *(f"pending_{m.value}" for m in MOVES),
)
GUIDANCE_FEATURES = tuple(f"guide_{m.value}" for m in MOVES)


def feature_names(include_guidance: bool) -> tuple[str, ...]:
    return LOCAL_FEATURES + (GUIDANCE_FEATURES if include_guidance else ())


def features(percept: Percept, model: WorldModel, include_guidance: bool) -> list[int]:
    here = percept.position
    exits = {move: cell for move, cell in model.neighbors(here)}
    row = [int(percept.dirty)]
    row += [int(move not in exits) for move in MOVES]
    row += [int(move in exits and model.needs_attention(exits[move])) for move in MOVES]
    if include_guidance:
        route = model.path(here, lambda p: p != here and model.needs_attention(p))
        heading = direction_between(here, route[0]) if route else None
        row += [int(move is heading) for move in MOVES]
    return row


def demonstrations(
    scenarios: list[VacuumScenario], include_guidance: bool, max_steps: int = 300
) -> tuple[list[list[int]], list[str]]:
    """Watch the goal-based teacher and record (features, action) pairs."""
    rows: list[list[int]] = []
    labels: list[str] = []
    for scenario in scenarios:
        teacher = GoalBasedAgent(labeler=scenario.layout.label)
        simulation = VacuumSimulation(scenario, teacher, max_steps=max_steps)
        while not simulation.finished:
            record = simulation.step()
            action = record.decision.action
            if action is not Action.STOP:
                rows.append(features(record.percept, teacher.model, include_guidance))
                labels.append(action.value)
    return rows, labels


class ImitationAgent(Agent):
    """Acts with the learned tree; stopping is still decided by the goal test."""

    kind = "imitation"
    name = "Imitation Learner (decision tree)"

    def __init__(
        self,
        tree: DecisionTreeClassifier,
        include_guidance: bool,
        labeler: Callable[[Position], str] = default_label,
    ) -> None:
        super().__init__(labeler)
        self.tree = tree
        self.include_guidance = include_guidance
        self.objective = "Imitate the teacher's behaviour learned from examples."
        self.reset()

    def reset(self) -> None:
        self._model = WorldModel()

    @property
    def model(self) -> WorldModel:
        return self._model

    def perceive(self, percept: Percept) -> None:
        self._model.update(percept, self.label)

    def _rule_for(self, row: list[int]) -> str:
        names = feature_names(self.include_guidance)
        path = self.tree.decision_path([row]).indices
        conditions = []
        for node in path:
            index = self.tree.tree_.feature[node]
            if index < 0:
                continue
            went_left = row[index] <= self.tree.tree_.threshold[node]
            conditions.append(f"{names[index]} = {'no' if went_left else 'yes'}")
        return "IF " + " AND ".join(conditions) if conditions else "always"

    def decide(self, percept: Percept) -> Decision:
        observation = describe_percept(percept, self.label)
        if not self._model.reachable_attention():
            action, rule, reason = Action.STOP, "Goal test", "Nothing left to clean."
            candidates: list[Candidate] = []
        else:
            row = features(percept, self._model, self.include_guidance)
            probabilities = self.tree.predict_proba([row])[0]
            action = Action(self.tree.predict([row])[0])
            rule = self._rule_for(row)
            reason = f"The learned tree predicts {action.value} for these features."
            candidates = [
                Candidate(label=c, action=Action(c), score=round(float(p), 3), selected=c == action)
                for c, p in zip(self.tree.classes_, probabilities)
            ]
        return Decision(
            action=action,
            rule=rule,
            observation=observation,
            knowledge=f"{len(self._model.cells)} rooms discovered.",
            objective=self.objective,
            available_actions=(*percept.open_moves, Action.SUCK, Action.STOP),
            reason=reason,
            next_consideration="Compute features from the next percept.",
            candidates=candidates,
        )


@dataclass
class ImitationResult:
    tree: DecisionTreeClassifier
    include_guidance: bool
    training_examples: int
    test_examples: int
    training_accuracy: float
    test_accuracy: float
    rules: str
    learner_completion: float
    learner_mean_steps: float
    teacher_completion: float
    teacher_mean_steps: float


def train_imitation(
    training: list[VacuumScenario],
    testing: list[VacuumScenario],
    include_guidance: bool = True,
    max_depth: int = 8,
    seed: int = 0,
    max_steps: int = 300,
) -> ImitationResult:
    rows, labels = demonstrations(training, include_guidance, max_steps)
    test_rows, test_labels = demonstrations(testing, include_guidance, max_steps)
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    tree.fit(rows, labels)

    learner, teacher = [], []
    for scenario in testing:
        for agent, bucket in (
            (ImitationAgent(tree, include_guidance, scenario.layout.label), learner),
            (GoalBasedAgent(scenario.layout.label), teacher),
        ):
            simulation = VacuumSimulation(scenario, agent, max_steps=max_steps).run()
            metrics = simulation.metrics()
            bucket.append((metrics.complete, metrics.steps))

    def rate(bucket):
        return sum(done for done, _ in bucket) / len(bucket)

    def steps(bucket):
        return sum(s for _, s in bucket) / len(bucket)

    return ImitationResult(
        tree=tree,
        include_guidance=include_guidance,
        training_examples=len(rows),
        test_examples=len(test_rows),
        training_accuracy=float(tree.score(rows, labels)),
        test_accuracy=float(tree.score(test_rows, test_labels)),
        rules=export_text(tree, feature_names=list(feature_names(include_guidance))),
        learner_completion=rate(learner),
        learner_mean_steps=steps(learner),
        teacher_completion=rate(teacher),
        teacher_mean_steps=steps(teacher),
    )
