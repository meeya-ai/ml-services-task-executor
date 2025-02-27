import asyncio
import json
import re
from functools import lru_cache
from functools import wraps
from typing import List, Literal, Dict, Optional

from bs4 import BeautifulSoup
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, RemoveMessage, AIMessage
from ruamel import yaml

from ml_tasks.storyboard_designer.state import State


def inject_config(**config):
    def decorator(func):
        if asyncio.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                merged_kwargs = {**config, **kwargs}
                return await func(*args, **merged_kwargs)

            return async_wrapper
        else:

            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                merged_kwargs = {**config, **kwargs}
                return func(*args, **merged_kwargs)

            return sync_wrapper

    return decorator


def with_msg_phase(msgs: List[BaseMessage], phase: str) -> List[BaseMessage]:
    """
    Assign a phase to a list of messages in place
    :param msgs: The list of messages.
    :param phase: The phase to assign.
    :return: The list of messages with the phase assigned.
    """

    for msg in msgs:
        msg.name = phase

    return msgs


def remove_messages_phase(state: State, target_name: str) -> List[RemoveMessage]:
    """
    Removes all messages from the state's 'messages' list that have a specific name.

    Parameters:
        state (dict): The current state which should contain a "messages" key with a list of messages.
        target_name (str): The name to match in order to remove messages.

    Returns:
        dict: An update to the state containing a list of RemoveMessage instructions.
    """
    removals = [RemoveMessage(id=msg.id) for msg in state.messages if msg.name == target_name]
    return removals


def format_raw_response(response: AIMessage, style: Literal["json", "yaml"] = "json") -> AIMessage:
    """
    Formats a raw response into an AIMessage.
    :param response: The raw response.
    :param style: The format of the response.
    :return: The AIMessage.
    """
    parsed = json.loads(response.content)

    if style == "json":
        content = json.dumps(parsed, indent="\t", separators=(",", ": "))
    elif style == "yaml":
        content = yaml.dump(parsed, indent=2)
    else:
        raise ValueError(f"Unsupported format: {format}")

    return AIMessage(content=content)


@lru_cache()
def load_chat_model(fully_specified_name: str) -> BaseChatModel:
    """
    Load a chat model from a fully specified name.
    :param fully_specified_name: The fully specified name of the model.
    :return: The chat model.
    """
    if "/" in fully_specified_name:
        provider, model = fully_specified_name.split("/", maxsplit=1)
    else:
        provider = ""
        model = fully_specified_name
    return init_chat_model(model, model_provider=provider)
