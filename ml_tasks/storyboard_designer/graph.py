from typing import Any, Dict, Literal, Optional, cast

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ml_tasks.shared.models import AssetCategory, Storyboard
from ml_tasks.shared.utils import load_chat_model, render_prompt
from ml_tasks.storyboard_designer import prompts
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from ml_tasks.storyboard_designer.state import InputState, OutputState, State
from ml_tasks.storyboard_designer.templates import TemplateManager
from ml_tasks.storyboard_designer.tools import query_assets


async def draft_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    configuration = AgentConfiguration.from_runnable_config(config)
    p = render_prompt(
        prompts.DRAFT_STORYBOARD_PLAN_SYSTEM_PROMPT,
        pitch=state.user_prompt,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=TemplateManager(configuration).get_template(state.game_style),
        asset_categories=AssetCategory.get_categories(state.game_style),
    )
    messages = [HumanMessage(content=p)] + state.messages
    model = load_chat_model(configuration.writing_model).bind_tools([query_assets])
    response = await model.ainvoke(messages)
    return {"messages": [response]}


async def create_storyboard_plan(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    configuration = AgentConfiguration.from_runnable_config(config)

    if state.planning_steps >= configuration.max_planning_steps:
        raise ValueError("Maximum planning steps reached")

    template_manager = TemplateManager(configuration)
    asset_categories = AssetCategory.get_categories(state.game_style)

    p = render_prompt(
        prompts.CREATE_STORYBOARD_PLAN_SYSTEM_PROMPT,
        pitch=state.user_prompt,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=template_manager.get_template(state.game_style),
        asset_categories=asset_categories,
    )

    messages = [HumanMessage(content=p)] + state.messages
    model = load_chat_model(configuration.planning_model).bind_tools([query_assets])
    response = await model.ainvoke(messages)
    return {"messages": [response], "planning_steps": 1}


def route_after_planning(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Literal["create_storyboard_plan", "construct_storyboard"]:
    """
    Route the agent after planning the storyboard. It can either reflect on the plan or construct the storyboard.
    :param state:
    :param config:
    :return:
    """
    last_message: BaseMessage = state.messages[-1]

    print(last_message.tool_calls[-1])

    if last_message.tool_calls and last_message.tool_calls[-1]["name"] == "query_assets":
        return "create_storyboard_plan"
    return "construct_storyboard"


async def construct_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    configuration = AgentConfiguration.from_runnable_config(config)
    p = render_prompt(
        prompts.CONSTRUCT_STORYBOARD_SYSTEM_PROMPT,
        length=state.ad_length_secs,
    )
    messages = [HumanMessage(p)] + state.messages
    model = load_chat_model(configuration.writing_model).with_structured_output(Storyboard)
    response = cast(Storyboard, await model.ainvoke(messages))
    return {"storyboard": response}


async def validate_storyboard_plan(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """Validates the storyboard plan for completeness and coherence."""
    configuration = AgentConfiguration.from_runnable_config(config)

    p = render_prompt(
        prompts.VALIDATE_STORYBOARD_SYSTEM_PROMPT,
        pitch=state.user_prompt,
        game_style=state.game_style,
        ad_requirements=TemplateManager(configuration).get_template(state.game_style),
    )

    messages = [HumanMessage(content=p)] + state.messages
    model = load_chat_model(configuration.planning_model)
    response = await model.ainvoke(messages)
    return {"messages": [response], "validation_result": response.content}


def route_after_validation(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Literal["create_storyboard_plan", "construct_storyboard"]:
    """Routes to either revision or construction based on validation results."""
    last_message: BaseMessage = state.messages[-1]
    validation_result = last_message.content

    # Route back to planning if validation failed
    if "[STATUS=NEEDS_REVISION]" in validation_result:
        return "create_storyboard_plan"
    return "construct_storyboard"


# ... [rest of the existing functions remain the same]

workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)

# Add all nodes
workflow.add_node(draft_storyboard)
workflow.add_node(create_storyboard_plan)
workflow.add_node(validate_storyboard_plan)
workflow.add_node(construct_storyboard)
workflow.add_node("query_assets_tool", ToolNode(tools=[query_assets]))

# Connect the graph
workflow.add_edge(START, "draft_storyboard")
workflow.add_edge("query_assets_tool", "create_storyboard_plan")

# Add conditional edges for the planning phase
workflow.add_conditional_edges(
    "draft_storyboard",
    tools_condition,
    {"tools": "query_assets_tool", END: "create_storyboard_plan"},
)
workflow.add_conditional_edges(
    "create_storyboard_plan",
    tools_condition,
    {"tools": "query_assets_tool", END: "create_storyboard_plan"},
)

workflow.add_edge("construct_storyboard", END)

graph = workflow.compile(name="StoryboardDesigner")
