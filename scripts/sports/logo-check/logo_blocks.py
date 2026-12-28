"""Local Roboflow Workflows plugin for a single, registered frame."""

from typing import Literal
from roboflow_workflows.prototypes.block import WorkflowBlock, WorkflowBlockManifest
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import (
    INTEGER_KIND,
    STRING_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    Selector,
)


class ShotManifest(WorkflowBlockManifest):
    type: Literal["logo_check/shot_review@v1"]
    predictions: Selector(kind=[OBJECT_DETECTION_PREDICTION_KIND])

    @classmethod
    def describe_outputs(cls):
        return [
            OutputDefinition(name="targets", kind=[OBJECT_DETECTION_PREDICTION_KIND]),
            OutputDefinition(name="call", kind=[STRING_KIND]),
            OutputDefinition(name="hits", kind=[INTEGER_KIND]),
        ]


class ShotReview(WorkflowBlock):
    @classmethod
    def get_manifest(cls):
        return ShotManifest

    @classmethod
    def get_init_parameters(cls):
        return ["review_fn"]

    def __init__(self, review_fn):
        self.review_fn = review_fn

    def run(self, predictions):
        people = predictions[predictions.class_id == 1]
        balls = predictions[predictions.class_id == 37]
        if not len(people) or not len(balls):
            raise ValueError("Expected both a player and a ball")
        player = people[
            (people.confidence * (people.xyxy[:, 3] - people.xyxy[:, 1]))
            .argmax()
            .item()
        ]
        ball = balls[balls.confidence.argmax().item()]
        targets = type(predictions).merge([player, ball])
        report = self.review_fn(targets)
        return {
            "targets": targets,
            "call": report["call"],
            "hits": report["right_hits"],
        }


def load_blocks():
    return [ShotReview]
