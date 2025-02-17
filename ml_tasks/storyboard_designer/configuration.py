"""
Define parameters for storyboard designer agent.
"""

from dataclasses import dataclass, field

from ml_tasks.shared.configuration import BaseConfiguration, LLMType
from ml_tasks.storyboard_designer import prompts


@dataclass(kw_only=True)
class AgentConfiguration(BaseConfiguration):
    """
    Configuration class for the storyboard designer agent.
    """

    # Models
    writing_model: LLMType = field(
        default="anthropic/claude-3-5-sonnet-20240620",
        metadata={"description": "The language model used for simple writing tasks"},
    )

    planning_model: LLMType = field(
        default="anthropic/claude-3-5-sonnet-20240620",
        metadata={"description": "The language model used for planning tasks"},
    )

    # Templates
    templates_dir: str = field(
        default="ml_tasks/storyboard_designer/template_specs",
        metadata={"description": "The directory containing the templates"},
    )

    # Prompts

    create_storyboard_plan_system_prompt: str = field(
        default=prompts.CREATE_STORYBOARD_PLAN_SYSTEM_PROMPT
    )

    validate_storyboard_system_prompt: str = field(
        default=prompts.VALIDATE_STORYBOARD_SYSTEM_PROMPT
    )

    construct_storyboard_system_prompt: str = field(
        default=prompts.CONSTRUCT_STORYBOARD_SYSTEM_PROMPT
    )

    # Execution
    max_planning_steps: int = field(
        default=15,
        metadata={"description": "The maximum number of planning steps allowed"},
    )
