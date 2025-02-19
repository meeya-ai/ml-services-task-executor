from typing import List, Generator

from pydantic import BaseModel, Field

from ml_tasks.shared.models import AssetGroup, AssetQuery, DraftStoryboardScene


class StoryboardDraftResult(BaseModel):
    """
    The result of a storyboard draft.
    """
    thoughts: str = Field(..., description="The thoughts of the AI.")
    pitch: str = Field(..., description="1 line pitch for a potential storyboard.")
    scenes: List[DraftStoryboardScene] = Field(..., description="The scenes in the storyboard, required")

    def get_asset_queries(self) -> Generator[AssetQuery, None, None]:
        """
        Get all asset queries from all scenes in the storyboard.
        """
        for scene in self.scenes:
            for asset_query in scene.asset_queries:
                yield asset_query


class QueryResult(BaseModel):
    query: AssetQuery = Field(...)
    results: list[AssetGroup] = Field(default_factory=list)
