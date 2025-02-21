import json
from enum import auto, StrEnum
from typing import Generator, List, Optional, Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

# Define fixed literal options for asset category names.
AssetCategoryLiteral = Literal[
    "backgrounds",
    "items",
    "still_characters",
    "modifiable_characters",
    "dressup_characters",
    # "ui"
]


class TemplateName(StrEnum):
    HIDDEN_OBJECTS = auto()
    NARRATIVE_CHOICES = auto()
    DRESS_UP_PAGINATION = auto()


class AssetCategoryType(BaseModel):
    """
    Asset categories that can be queried.
    """
    name: AssetCategoryLiteral = Field(..., description="The name of the asset category.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AssetCategoryType):
            return False
        return self.name == other.name


class AssetCategoryTypeWithDesc(AssetCategoryType):
    """
    Extended asset category with additional descriptive fields.
    """
    abbr: str
    desc: Optional[str]
    excluded: Optional[List[TemplateName]] = Field(default=None)
    tag_example: Optional[str] = Field(default=None)


class AssetCategory:
    BACKGROUNDS = AssetCategoryTypeWithDesc(
        name="backgrounds",
        abbr="BG",
        desc="The backmost asset upon which elements are placed. May come in both day and night variations.",
        tag_example="romance inside modern cozy bedroom daytime bed chair closet bedside_lamp"
    )

    ITEMS = AssetCategoryTypeWithDesc(
        name="items",
        abbr="IT",
        desc="Non-character items that can be placed in a scene. Usually, you can interact with them at some point.",
        tag_example="romance accessory jewelery ring antique luxury gold black_stone",
    )

    STILL_CHARACTERS = AssetCategoryTypeWithDesc(
        name="still_characters",
        abbr="SC",
        desc="Static front-facing characters that do not exhibit movement or changes in expression. Ideal for "
             "supporting characters.",
        tag_example="action mystery human male indian medieval antique face_neutral clothing_armor "
                    "clothing_casual hair_long hair_black"
    )

    MODIFIABLE_CHARACTERS = AssetCategoryTypeWithDesc(
        name="modifiable_characters",
        abbr="MC",
        desc="Dynamic front-facing characters capable of changing facial expressions, clothing, or "
             "accessories based on pre-set variations.",
        tag_example="outfit male face_shocked asian masculine formal business green suit shirt open_collar"
    )

    DRESSUP_CHARACTERS = AssetCategoryTypeWithDesc(
        name="dressup_characters",
        abbr="DC",
        desc="Fully customizable characters designed for dress-up games, starting with a base and allowing the "
             "addition of various clothing pieces, accessories, and hairstyles.",
        tag_example="face_happy female black casual skirt party hair_long hair_black",
        excluded=[TemplateName.DRESS_UP_PAGINATION, TemplateName.NARRATIVE_CHOICES,
                  TemplateName.HIDDEN_OBJECTS],
    )

    # UI = AssetCategoryTypeWithDesc(
    #     name="ui",
    #     abbr="UI",
    #     desc="These components include buttons, dialogs, tooltips, and other graphical elements that help users "
    #          "navigate, control, and access features within the interface.",
    # )

    __all__ = [BACKGROUNDS, ITEMS, STILL_CHARACTERS, MODIFIABLE_CHARACTERS, DRESSUP_CHARACTERS]

    @staticmethod
    def get_category(name: str) -> AssetCategoryType:
        """
        Get an asset category by name.
        :param name: The name of the asset category.
        :return: The asset category.
        """
        for category in AssetCategory.__all__:
            if category.name == name:
                return category
        raise ValueError(f"Invalid asset category: {name}")

    @staticmethod
    def get_categories(template_name: TemplateName) -> List[AssetCategoryType]:
        """
        Get all asset categories that support the specified template.
        :param template_name: The template name to filter by.
        :return: A list of asset categories that support the specified template.
        """
        categories = []
        for category in AssetCategory.__all__:
            included = category.excluded is None or template_name not in category.excluded

            if included:
                categories.append(category)

        return categories


class AssetQuery(BaseModel):
    """
    An asset that can be used in a storyboard.
    """
    category: AssetCategoryType = Field(..., description="The category of the asset.")
    tags: List[str] = Field(default_factory=list, description="The tags associated with the asset.")

    def __hash__(self) -> int:
        return hash((self.category.name, frozenset(self.tags)))


class Asset(AssetQuery):
    """
    An asset that can be used in a storyboard.
    """
    name: str = Field(..., description="The filename of the asset.")
    path: str = Field(...)


class AssetRef(BaseModel):
    """
    A reference to an asset.
    """
    category: AssetCategoryLiteral
    name: str = Field(..., description="The filename of the asset group.")
    child_name: str = Field(..., description="The filename of the asset.")


class AssetGroup(BaseModel):
    """
    An asset group that can be used in a storyboard.
    """
    name: str = Field(..., description="The folder of the asset group")
    path: str = Field(..., description="The path to the asset.")
    category: AssetCategoryType = Field(...)
    tags: List[str] = Field(default_factory=list, description="The most relevant keywords associated with the asset.")
    confidence: Optional[float] = Field(None)
    children: List[Asset] = Field(default_factory=list, description="The components or variations of the asset group")


class SceneDialog(BaseModel):
    """
    A specific dialogue in a scene.
    """
    character: str = Field(...)
    text: str = Field(...)


class DraftStoryboardScene(BaseModel):
    """
    A specific scene as part of the storyboard.
    """
    name: str = Field(...)
    outgoing_scenes: List[str] = Field(default_factory=list,
                                       description="List of scenes that this scene transitions to")
    description: Optional[str] = Field(None)
    asset_queries: List[AssetQuery] = Field(default_factory=list, description="List of asset queries in the scene")
    dialogues: List[SceneDialog] = Field(default_factory=list, description="List of dialogues in the scene")
    narration: Optional[str] = Field(None, description="Narration for the scene")
    comments: Optional[str] = Field(None, description="Comments for the scene")


class StoryboardScene(DraftStoryboardScene):
    """
    A specific scene as part of the storyboard.
    """
    verified_assets: List[AssetRef] = Field(
        default_factory=list,
        description="List of verified asset groups used in this scene; existence confirmed via asset query.",
    )


class Storyboard(BaseModel):
    """
    A generated storyboard. If the plan was not generated, the scenes will be empty.
    Otherwise, scenes should be populated with the scenes mapped into the specified format.
    """
    name: str = Field(..., description="Name of the storyboard")
    final: bool = Field(..., description="Whether the storyboard is finalized")
    thoughts: List[str] = Field(default_factory=list, description="The thoughts of the AI")
    description: Optional[str] = Field(None, description="Description of the storyboard")
    scenes: List[StoryboardScene] = Field(default_factory=list, description="List of scenes in the storyboard")

    def to_message(self) -> AIMessage:
        return AIMessage(
            content=f"Current Storyboard:\n{self.model_dump_json(indent=2)}"
        )

    def get_asset_queries(self) -> Generator[Asset, None, None]:
        """
        Get all assets in the storyboard.
        :return: A generator of all assets in the storyboard.
        """
        for scene in self.scenes:
            # Assuming a field like unverified_assets exists in your scene.
            for asset in scene.asset_queries:
                yield asset

    def clear_thoughts(self):
        """
        Clear the thoughts of the AI.
        """
        self.thoughts = []

    def merge_thoughts(self, previous: 'Storyboard'):
        """
        Merge the thoughts of the AI from the previous storyboard.
        """
        self.thoughts = previous.thoughts + self.thoughts

    def clear_asset_queries(self):
        """
        Clear the asset queries of the AI.
        """
        for scene in self.scenes:
            scene.asset_queries = []

    def to_json(self):
        """
        Convert the storyboard to a YAML string.
        """
        return json.dumps(self.dict(), indent=2)


class StoryboardWithVisualization(Storyboard):
    """
    A storyboard with a visualization.
    """
    s3_url: str = Field(..., description="The S3 URL to the storyboard visualization.")
