from enum import StrEnum, auto
from typing import Generator, List, Optional, Set

from pydantic import BaseModel, Field


class TemplateName(StrEnum):
    HIDDEN_OBJECTS = auto()
    DRESS_UP = auto()


class AssetCategoryType(BaseModel):
    """
    Asset categories that can be queried.
    """

    name: str = Field(..., description="The name of the asset category.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AssetCategoryType):
            return False

        return self.name == other.name


class AssetCategoryTypeWithDesc(AssetCategoryType):
    """
    Asset categories that can be queried.
    """

    abbr: str
    desc: Optional[str]
    templates: Optional[List[TemplateName]] = Field(default=None)


class AssetCategory:
    BACKGROUNDS = AssetCategoryTypeWithDesc(
        name="background",
        abbr="BG",
        desc="The foundational layer of a scene, serving as the visual setting upon which all other elements, "
        "such as characters and objects, are placed. Backgrounds establish the environment and atmosphere, "
        "providing context and depth to the composition.",
    )

    ITEMS = AssetCategoryTypeWithDesc(
        name="item",
        abbr="IT",
        desc="Non-character objects that can be strategically placed within a scene to enhance storytelling, realism, "
        "or interactivity. These can include a wide range of elements, such as furniture, plants, vehicles, or "
        "decorative objects, helping to enrich the visual world. Items are often clickable.",
    )

    STILL_CHARACTERS = AssetCategoryTypeWithDesc(
        name="still_character",
        abbr="SC",
        desc="Static characters that do not exhibit movement or changes in expression. They feature fixed clothing, "
        "hairstyles, and poses, making them ideal for background roles, crowd scenes, or non-interactive elements "
        "within a composition.",
    )

    MODIFIABLE_CHARACTERS = AssetCategoryTypeWithDesc(
        name="modifiable_character",
        abbr="MC",
        desc="Dynamic characters capable of changing facial expressions, clothing, or accessories based on "
        "pre-set variations. These versatile figures are well-suited for main characters or interactive scenes "
        "where emotional and visual diversity is required to convey nuanced storytelling.",
    )

    DRESSUP_CHARACTERS = AssetCategoryTypeWithDesc(
        name="dressup_character",
        abbr="DC",
        desc=" Fully customizable characters designed for dress-up games, starting with a base "
        "(nude or minimal clothing) and allowing the addition of various clothing pieces, accessories, and "
        "hairstyles. These characters enable players to mix and match outfits, creating unique looks and "
        " enhancing interactivity in fashion or character customization experiences.",
        templates=[TemplateName.DRESS_UP],
    )

    UI = AssetCategoryTypeWithDesc(
        name="ui",
        abbr="UI",
        desc="User interface elements that facilitate interaction between the user and the application. "
        "These components include buttons, icons, menus, sliders, and other graphical elements that help "
        "users navigate, control, and access features within the interface.",
    )

    __all__ = [BACKGROUNDS, ITEMS, STILL_CHARACTERS, MODIFIABLE_CHARACTERS, DRESSUP_CHARACTERS, UI]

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
        return [
            category
            for category in AssetCategory.__all__
            if not category.templates or template_name in category.templates
        ]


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


class AssetGroup(BaseModel):
    """
    An asset that can be used in a storyboard.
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


class SceneDialog(BaseModel):
    """
    A specific dialogue in a scene.
    """

    character: str = Field(...)
    text: str = Field(...)


class StoryboardScene(BaseModel):
    """
    A specific scene as part of the storyboard.
    """

    name: str = Field(...)
    outgoing_scenes: List[str] = Field(
        default_factory=list, description="List of scenes that this scene transitions to"
    )
    description: Optional[str] = Field(None)

    verified_assets: List[AssetGroup] = Field(
        default_factory=list,
        description="List of verified asset groups used in this scene; existence confirmed via asset query.",
    )

    unverified_assets: List[AssetQuery] = Field(
        default_factory=list, description="List of pending assets we still need to query from DB"
    )

    missing_assets: List[AssetQuery] = Field(
        default_factory=list,
        description="List of missing assets for this scene; no relevant matches found in asset query",
    )

    dialogues: List[SceneDialog] = Field(
        default_factory=list, description="List of dialogues in the scene"
    )
    narration: Optional[str] = Field(None, description="Narration for the scene")
    comments: Optional[str] = Field(None, description="Comments for the scene")


class Storyboard(BaseModel):
    """
    A generated storyboard. If the plan was not generated, the scenes will be empty. Otherwise, scenes
    should be populated with the scenes mapped into the specified format.
    """

    name: str = Field(..., description="Name of the storyboard")
    plan_generated: bool = Field(..., description="Whether the plan was generated")
    description: Optional[str] = Field(None, description="Description of the storyboard")
    scenes: List[StoryboardScene] = Field(
        default_factory=list, description="List of scenes in the storyboard"
    )

    def get_unverified_assets(self) -> Generator[Asset, None, None]:
        """
        Get all assets in the storyboard.
        :return: A generator of all assets in the storyboard.
        """
        for scene in self.scenes:
            for asset in scene.unverified_assets:
                yield asset
