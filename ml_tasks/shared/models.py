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
        tag_example="romance inside modern cozy bedroom daytime bed chair closet bedside_lamp",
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
                    "clothing_casual hair_long hair_black",
    )

    MODIFIABLE_CHARACTERS = AssetCategoryTypeWithDesc(
        name="modifiable_characters",
        abbr="MC",
        desc="Dynamic front-facing characters capable of changing facial expressions, clothing, or "
             "accessories based on pre-set variations.",
        tag_example="outfit male face_shocked asian masculine formal business green suit shirt open_collar",
    )

    DRESSUP_CHARACTERS = AssetCategoryTypeWithDesc(
        name="dressup_characters",
        abbr="DC",
        desc="Fully customizable characters designed for dress-up games, starting with a base and allowing the "
             "addition of various clothing pieces, accessories, and hairstyles.",
        tag_example="face_happy female black casual skirt party hair_long hair_black",
        excluded=[
            TemplateName.DRESS_UP_PAGINATION,
            TemplateName.NARRATIVE_CHOICES,
            TemplateName.HIDDEN_OBJECTS,
        ],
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

    id: Optional[str] = Field(
        None, description="The unique identifier of the asset query, only used for reusing assets."
    )
    category: AssetCategoryType = Field(..., description="The category of the asset.")
    tags: List[str] = Field(default_factory=list, description="The tags associated with the asset.")

    def merged_with(self, other: "AssetQuery") -> "AssetQuery":
        """
        Merge two asset queries together.
        """
        return AssetQuery(category=self.category, tags=list(set(self.tags + other.tags)))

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
    tags: List[str] = Field(
        default_factory=list, description="The most relevant keywords associated with the asset."
    )
    confidence: Optional[float] = Field(None)
    children: List[Asset] = Field(
        default_factory=list, description="The components or variations of the asset group"
    )


class DecisionPoint(BaseModel):
    """
    A choice that a user can make in the game.
    """

    options: List[str] = Field(..., description="The options that the user can choose from")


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
    outgoing_scenes: List[str] = Field(
        default_factory=list, description="List of scenes that this scene transitions to"
    )
    description: Optional[str] = Field(None)
    asset_queries: List[AssetQuery] = Field(
        default_factory=list, description="List of asset queries in the scene"
    )
    dialogues: List[SceneDialog] = Field(
        default_factory=list, description="List of dialogues in the scene"
    )
    narration: Optional[str] = Field(None, description="Narration for the scene")
    comments: Optional[str] = Field(None, description="Comments for the scene")


class StoryboardScene(BaseModel):
    """
    A scene inside a storyboard.
    """

    name: str = Field(...)
    outgoing_scenes: List[str] = Field(
        default_factory=list, description="List of scenes that this scene transitions to"
    )
    description: str = Field(
        ..., description="3-4 sentence description of the scene's contents and events."
    )
    background: AssetRef = Field(..., description="The background for the scene")
    assets: List[AssetRef] = Field(
        default_factory=list, description="List of asset references used in this scene"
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

    def get_verified_assets(self) -> Generator[AssetRef, None, None]:
        """
        Get all assets that have been verified.
        """
        yield self.background
        for asset in self.assets:
            yield asset


class Storyboard(BaseModel):
    """
    A generated storyboard that only uses references to assets that have been previously queried
    """

    name: str = Field(..., description="The name of the storyboard")
    pitch: str = Field(..., description="The pitch or high-level concept for the storyboard")
    scenes: List[StoryboardScene] = Field(
        default_factory=list, description="List of scenes in the storyboard"
    )

    def get_verified_assets(self) -> Generator[AssetRef, None, None]:
        """
        Get all assets that have been verified.
        """
        for scene in self.scenes:
            yield from scene.get_verified_assets()
