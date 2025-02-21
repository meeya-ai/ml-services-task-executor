from typing import List, Generator, Optional

from pydantic import BaseModel, Field

from ml_tasks.shared.models import (
    AssetGroup,
    AssetQuery,
    DraftStoryboardScene,
    SceneDialog,
    AssetRef,
    DecisionPoint, Storyboard,
)


class QueryResult(BaseModel):
    """
    Represents the result of an asset query, including the queried parameters and a list of potential matching asset
    groups.
    """

    query: AssetQuery = Field(...)
    results: list[AssetGroup] = Field(default_factory=list)


class ChainThoughtModel(BaseModel):
    thoughts: List[str] = Field(
        default_factory=list,
        description="A list of thoughts or planning steps that guide reasoning. This field must be completed before "
                    "any other fields in the returned JSON.",
    )

    def add_previous_thoughts(self, previous: "ChainThoughtModel") -> None:
        """Merge thoughts from another instance into this one."""
        if isinstance(previous, ChainThoughtModel):
            self.thoughts = previous.thoughts + self.thoughts

    def clear_thoughts(self) -> None:
        """Clear all thoughts."""
        self.thoughts.clear()


class StoryboardScenePlan(BaseModel):
    """
    Represents a scene we want to include in the storyboard plan.
    """

    name: str = Field(..., description="The name of the scene.")
    outgoing_scenes: List[str] = Field(
        default_factory=list, description="List of scenes that this scene transitions to"
    )
    decision_points: List[DecisionPoint] = Field(
        default_factory=list, description="List of decision points in the scene, if any"
    )
    purpose: str = Field(..., description="Indicate how this scene serve the narrative")
    description: str = Field(
        ..., description="3-4 sentence description of the scene's contents and events."
    )
    dialogues: List[SceneDialog] = Field(
        default_factory=list, description="Optional list of character dialogs in the scene"
    )
    narration: Optional[str] = Field(
        None, description="Narration displayed to the user for the scene, if any"
    )


class StoryboardPlan(ChainThoughtModel):
    """
    Represents a detailed high-level plan to create a storyboard that aligns with the user pitch and requirements.
    """

    name: str = Field(..., description="Short descriptive name for the storyboard")
    pitch: str = Field(
        ..., description="1-2 sentence pitch or high-level concept for the storyboard"
    )
    scenes: List[StoryboardScenePlan] = Field(
        default_factory=list, description="List of scenes in the storyboard"
    )


class PendingStoryboardDraftScene(BaseModel):
    """
    Represents a draft scene with all the asset queries necessary to build this scene.
    """

    name: str
    description: str = Field(
        ..., description="3-4 sentence description of the scene's contents and events."
    )
    background: AssetQuery = Field(..., description="The background asset query for the scene")
    assets: List[AssetQuery] = Field(
        default_factory=list,
        description="List of asset queries for the scene, including ALL characters, objects, etc. needed.",
    )
    decision_points: List[DecisionPoint] = Field(
        default_factory=list, description="List of decision points in the scene, if any"
    )

    dialogues: List[SceneDialog] = Field(
        default_factory=list, description=" List of dialogues in the scene, if any"
    )
    narration: Optional[str] = Field(
        None, description="Narration displayed to the user for the scene, if any"
    )


class PendingStoryboardDraft(ChainThoughtModel):
    """
    Represents a work-in-progress draft storyboard using asset queries instead of finalized assets.
    Maintain consistency by prioritizing the same assets or their variations across scenes.
    """

    name: str = Field(..., description="Short descriptive name for the storyboard")
    pitch: str = Field(..., description="1-2 line pitch or high-level concept for the storyboard")
    scenes: List[PendingStoryboardDraftScene] = Field(
        default_factory=list, description="List of scenes in the storyboard"
    )


class StoryboardDraftScene(BaseModel):
    """
    Represents a scene in a draft storyboard with all the necessary assets to build this scene.
    """

    name: str
    description: str = Field(
        ..., description="3-4 sentence description of the scene's contents and events."
    )
    background: QueryResult = Field(..., description="The background asset group for the scene")
    assets: List[QueryResult] = Field(
        default_factory=list,
        description="A list of query results for all required assets in the scene, including all characters,"
                    " objects, and other necessary elements.",
    )
    decision_points: List[DecisionPoint] = Field(
        default_factory=list, description="List of decision points in the scene, if any"
    )
    dialogues: List[SceneDialog] = Field(
        default_factory=list, description="List of dialogues in the scene, if any"
    )
    narration: Optional[str] = Field(
        None, description="Narration displayed to the user for the scene, if any"
    )

    @staticmethod
    def from_pending(pending: PendingStoryboardDraftScene) -> "StoryboardDraftScene":
        return StoryboardDraftScene(
            name=pending.name,
            description=pending.description,
            background=QueryResult(query=pending.background, results=[]),
            assets=[QueryResult(query=asset, results=[]) for asset in pending.assets],
            decision_points=pending.decision_points,
            dialogues=pending.dialogues,
            narration=pending.narration,
        )


class StoryboardDraft(ChainThoughtModel):
    """
    A work-in-progress draft storyboard containing multiple retrieved asset group options for each required scene asset.
    """

    name: str = Field(..., description="Short descriptive name for the storyboard")
    pitch: str = Field(..., description="1-2 line pitch or high-level concept for the storyboard")
    scenes: List[StoryboardDraftScene] = Field(
        default_factory=list, description="List of scenes in the storyboard"
    )

    @staticmethod
    def from_pending(pending: PendingStoryboardDraft) -> "StoryboardDraft":
        return StoryboardDraft(
            name=pending.name,
            pitch=pending.pitch,
            scenes=[StoryboardDraftScene.from_pending(scene) for scene in pending.scenes],
        )


class CategorySummary(BaseModel):
    """
    Represents a summary of the categories and tags used in a storyboard plan.
    """

    category: str = Field(..., description="The category of the asset group")
    summaries: List[str] = Field(
        default_factory=list, description="List of tag summaries for the category"
    )


class FeasibilityAnalysis(ChainThoughtModel):
    """
    Evaluate the feasibility of a storyboard plan by verifying that the retrieved assets from queries are sufficient for
    construction, assessing completeness on a scene-by-scene basis.
    """

    name: str = Field(..., description="The name of the storyboard plan.")
    is_feasible: bool = Field(
        ...,
        description="Check whether the retrieved assets are sufficient for the proposed"
                    " storyboard, or an adapted version of it.",
    )
    reasons: List[str] = Field(
        default_factory=list, description="List of reasons why the plan is feasible or not."
    )

    category_summaries: List[CategorySummary] = Field(
        default_factory=list,
        description="List of summaries for returned assets in each category"
    )


class RewriteAnalysis(ChainThoughtModel):
    """
    Evaluate the feasibility of coming up with a new compliant storyboard plan using retrieved assets.
    """
    name: str = Field(..., description="The name of the storyboard plan.")
    is_feasible: bool = Field(..., description="Check whether the retrieved assets are sufficient for an adapted"
                                               " yet compliant version of the current storyboard.")
    storyboard_plan: Optional[StoryboardPlan] = Field(default=None, description="The new storyboard plan")


class FinalStoryboard(ChainThoughtModel):
    """
    Storyboard with chain of thought.
    """
    storyboard: Storyboard = Field(..., description="The final storyboard")


class ValidationResult(ChainThoughtModel):
    """
    Represents the result of validating a storyboard for certain criteria.
    """

    validated: bool = Field(..., description="Whether the storyboard meets the validation criteria")
