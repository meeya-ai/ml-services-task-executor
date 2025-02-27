"""
Define parameters for storyboard designer agent.
"""

from dataclasses import dataclass, field
from typing import Literal

from ml_tasks.shared.configuration import BaseConfiguration, LLMType
from ml_tasks.storyboard_designer.file_retrievers import TemplateManager, JinjaRenderer
import os

@dataclass(kw_only=True)
class AgentConfiguration(BaseConfiguration):
    """
    Configuration class for the storyboard designer agent.
    """

    # Models
    decision_model: LLMType = field(
        default="openai/gpt-4o",
        metadata={"description": "The language model used for simple writing tasks"},
    )

    writing_model: LLMType = field(
        default="openai/gpt-4o",
        metadata={"description": "The language model used for decision making tasks"},
    )

    planning_model: LLMType = field(
        default="openai/o3-mini",
        metadata={"description": "The language model used for planning tasks"},
    )

    # Templates
    templates_dir: str = field(
        default="ml_tasks/storyboard_designer/template_specs",
        metadata={"description": "The directory containing the templates"},
    )

    prompts_dir: str = field(
        default="ml_tasks/storyboard_designer/prompts",
        metadata={"description": "The directory containing the prompts"},
    )

    # Execution
    pitch_variations: int = field(
        default=5,
        metadata={
            "description": "The number of pitches to generate before the model decides the best one"
        },
    )

    storyboard_message_style: Literal["json", "yaml"] = field(
        default="json",
        metadata={"description": "The style to use for raw storyboard message rendering"},
    )

    max_asset_groups_returned: int = field(
        default=2,
        metadata={
            "description": "The maximum number of asset groups to return from an asset query"
        },
    )

    max_tags_kept_per_asset: int = field(
        default=8,
        metadata={"description": "The maximum number of tags to use for each asset"},
    )

    # Storyboard
    s3_storyboard_bucket: str = field(
        default=os.environ.get("S3_MOODBOARD_BUCKET", "s3://meeya-moodboards"),
        metadata={"description": "The S3 bucket to store the storyboard in"},
    )

    s3_assets_dir: str = field(
        default=os.environ.get("S3_ASSETS_BUCKET", "meeya-choices-assets-clean"),
        metadata={"description": "The S3 directory to pull assets from"},
    )

    @property
    def template_manager(self):
        return TemplateManager(self)

    @property
    def prompt_renderer(self):
        return JinjaRenderer(
            self,
        )
