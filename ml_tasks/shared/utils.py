import jinja2
from jinja2 import BaseLoader, Environment
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def render_prompt(prompt: str, **kwargs):
    """
    Render a prompt with the given keyword arguments.
    """
    rtemplate = Environment(loader=BaseLoader()).from_string(prompt)
    return rtemplate.render(**kwargs)


def load_chat_model(fully_specified_name: str, temp: int = 0.5) -> BaseChatModel:
    """
    Load a chat model from a fully specified name.
    :param fully_specified_name: The fully specified name of the model.
    :param temp: The temperature of the model.
    :return: The chat model.
    """
    if "/" in fully_specified_name:
        provider, model = fully_specified_name.split("/", maxsplit=1)
    else:
        provider = ""
        model = fully_specified_name
    return init_chat_model(model, model_provider=provider, temperature=temp)
