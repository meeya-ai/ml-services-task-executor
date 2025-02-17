"""
Define parameters for a langgraph agent
"""

from dataclasses import dataclass, field, fields
from typing import Annotated, Optional, Type, TypeAlias, TypeVar

from langchain_core.runnables import RunnableConfig, ensure_config

LLMType: TypeAlias = Annotated[str, {"__template_metadata__": {"kind": "llm"}}]
T: TypeVar = TypeVar("T", bound="AgentConfiguration")


@dataclass(kw_only=True)
class BaseConfiguration:
    """
    Configuration class for the storyboard designer agent.
    """

    @classmethod
    def from_runnable_config(cls: Type[T], config: Optional[RunnableConfig] = None) -> T:
        """Create an IndexConfiguration instance from a RunnableConfig object.

        Args:
            cls (Type[T]): The class itself.
            config (Optional[RunnableConfig]): The configuration object to use.

        Returns:
            T: An instance of IndexConfiguration with the specified configuration.
        """
        config = ensure_config(config)
        configurable = config.get("configurable") or {}
        _fields = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in configurable.items() if k in _fields})
