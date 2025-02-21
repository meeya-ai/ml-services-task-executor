"""
Define parameters for storyboard designer agent.
"""

from dataclasses import dataclass, field

from ml_tasks.shared.configuration import BaseConfiguration, LLMType
from ml_tasks.storyboard_designer.file_retrievers import TemplateManager, JinjaRenderer


@dataclass(kw_only=True)
class AgentConfiguration(BaseConfiguration):
    """
    Configuration class for the storyboard designer agent.
    """

    # Models
    writing_model: LLMType = field(
        default="openai/gpt-4o",
        metadata={"description": "The language model used for simple writing tasks"},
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
        default="ml_tasks/storyboard_designer/messages",
        metadata={"description": "The directory containing the messages"},
    )

    # Execution
    max_planning_steps: int = field(
        default=15,
        metadata={"description": "The maximum number of planning steps allowed"},
    )

    assets_returned: int = field(
        default=3,
        metadata={"description": "The maximum number of assets to return from a query"},
    )

    max_query_tags_preserved: int = field(
        default=3,
        metadata={"description": "How many query tags to preserve when returning assets"}
    )

    max_result_tags_preserved: int = field(
        default=15,
        metadata={"description": "How many result tags to preserve when returning assets"}
    )

    persistent_planning_context: bool = field(
        default=True,
        metadata={"description": "Whether to use a persistent planning context across nodes"}
    )

    # Storyboard
    s3_storyboard_bucket: str = field(
        default="storyboard-designer",
        metadata={"description": "The S3 bucket to store the storyboard in"}
    )

    @property
    def template_manager(self):
        return TemplateManager(self)

    @property
    def prompt_renderer(self):
        return JinjaRenderer(
            self,
        )
