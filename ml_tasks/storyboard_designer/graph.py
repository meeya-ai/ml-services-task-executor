import asyncio
import json
import textwrap
from typing import Any, Dict, Optional, cast, Literal, List
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from ml_tasks.shared.models import AssetCategory, Storyboard
from ml_tasks.shared.utils import load_chat_model
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from ml_tasks.storyboard_designer.file_retrievers import Prompt
from ml_tasks.storyboard_designer.models import StoryboardDraftResult
from ml_tasks.storyboard_designer.state import InputState, OutputState, State
from ml_tasks.storyboard_designer.tools import query_assets

workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)

graph = workflow.compile(name="StoryboardDesigner")
