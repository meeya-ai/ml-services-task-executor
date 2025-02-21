import asyncio
from enum import auto, StrEnum
from typing import Dict, Any, Optional
from uuid import uuid4

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import START, END
from langgraph.graph import StateGraph

from ml_tasks.shared.logging_conf import logger
from ml_tasks.shared.models import AssetCategory, AssetQuery
from ml_tasks.shared.utils import inject_config, load_chat_model, with_msg_phase, remove_messages_phase, \
    format_raw_response
from ml_tasks.storyboard_designer.tools import query_assets
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from ml_tasks.storyboard_designer.file_retrievers import Prompt
from ml_tasks.storyboard_designer.models import StoryboardPlan, PendingStoryboardDraft, StoryboardDraft
from ml_tasks.storyboard_designer.state import InputState, OutputState, State


class MessagePhase(StrEnum):
    SYSTEM_PROMPT = auto()
    DESIGN_PITCH = auto()
    DRAFT_SCENES = auto()
    GENERATE_QUERIES = auto()


@inject_config(phase=MessagePhase.SYSTEM_PROMPT)
async def init(state: State, config: Optional[RunnableConfig] = None, **kwargs) -> Dict[str, Any]:
    """
    Initialize the agent with a system prompt.
    """
    logger.info("Executing node: init")
    config = AgentConfiguration.from_runnable_config(config)
    system_prompt: str = config.prompt_renderer.render(
        Prompt.SYSTEM_PROMPT,
        user_prompt=state.user_prompt,
        category_name=state.game_style,
        category_requirements=config.template_manager.get_template(state.game_style),
    )

    system_prompt_message = SystemMessage(content=system_prompt)
    logger.debug(f"Generated system prompt:\n{system_prompt}")
    return {"messages": with_msg_phase([system_prompt_message], kwargs['phase'])}


@inject_config(
    model=AgentConfiguration.writing_model,
    phase=MessagePhase.DESIGN_PITCH
)
async def design_pitch(state: State, config: Optional[RunnableConfig] = None, **kwargs) -> Dict[str, Any]:
    """
    Generate a design pitch for the user.
    """
    config = AgentConfiguration.from_runnable_config(config)
    pitch_prompt: str = config.prompt_renderer.render(Prompt.DESIGN_PITCH, pitch_variations=config.pitch_variations)

    new_messages = [HumanMessage(content=pitch_prompt)]
    message_history = state.get_message_history(concat=new_messages)
    model = load_chat_model(kwargs['model'])
    new_messages.append(await model.ainvoke(message_history))
    logger.debug(f"Generated pitch message:\n{new_messages[-1].content}")

    return {
        "messages": with_msg_phase(new_messages, kwargs['phase']),
        "pitches_generated": 1
    }


@inject_config(
    phase=MessagePhase.DRAFT_SCENES,
    model=AgentConfiguration.writing_model
)
async def draft_scenes(state: State, config: Optional[RunnableConfig] = None, **kwargs) -> Dict[str, Any]:
    """
    Draft scenes for the user.
    """
    config = AgentConfiguration.from_runnable_config(config)
    scene_prompt: str = config.prompt_renderer.render(Prompt.DRAFT_SCENES)

    new_messages = [HumanMessage(content=scene_prompt)]
    message_history = state.get_message_history(concat=new_messages)
    model = load_chat_model(kwargs['model']).with_structured_output(StoryboardPlan, include_raw=True)
    response = await model.ainvoke(message_history)

    new_messages.append(format_raw_response(response['raw'], config.storyboard_message_style))

    # Clean up pitch messages
    removals = remove_messages_phase(state, MessagePhase.DESIGN_PITCH)

    return {"messages": with_msg_phase(new_messages, kwargs['phase']) + removals}


@inject_config(
    phase=MessagePhase.GENERATE_QUERIES,
    model=AgentConfiguration.planning_model
)
async def generate_queries(state: State, config: Optional[RunnableConfig] = None, **kwargs) -> Dict[str, Any]:
    """
    Generate queries for the user.
    """
    config = AgentConfiguration.from_runnable_config(config)
    query_prompt: str = config.prompt_renderer.render(
        Prompt.GENERATE_QUERIES,
        asset_categories=AssetCategory.get_categories(state.game_style)
    )

    message_history = state.get_message_history(concat=[HumanMessage(content=query_prompt)])
    model = load_chat_model(kwargs['model']).with_structured_output(PendingStoryboardDraft)
    response = await model.ainvoke(message_history)

    # Clean up scene messages
    removals = remove_messages_phase(state, MessagePhase.DRAFT_SCENES)

    return {"pending_storyboard_draft": response, "messages": removals}


def _gather_pending_assets(state: State) -> Dict[str, AssetQuery]:
    """
    Gather all pending asset queries from the state.
    """
    if not state.pending_storyboard_draft:
        raise ValueError("No pending storyboard draft found in state")

    asset_queries = {}
    for scene in state.pending_storyboard_draft.scenes:
        # Combine the background and all other assets for the scene.
        for asset in [scene.background] + scene.assets:
            # Assign a new id if one is not already present.
            asset.id = asset.id or uuid4().hex

            if asset.id in asset_queries:
                existing = asset_queries[asset.id]
                if existing.category != asset.category:
                    raise ValueError(
                        f"Asset query {asset.id} has a different category than the previous query"
                    )
                asset_queries[asset.id] = existing.merged_with(asset)
            else:
                asset_queries[asset.id] = asset

    logger.info(f"Gathered {len(asset_queries)} asset queries from the pending storyboard draft")
    return asset_queries


async def asset_semantic_search(
    state: State, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Generate semantic search queries for each pending asset and return a mapping of asset ID to query result.
    """
    config = AgentConfiguration.from_runnable_config(config)
    asset_queries = _gather_pending_assets(state)

    # Create a mapping of asset ID to task
    tasks = {
        asset_id: asyncio.create_task(
            query_assets.ainvoke(
                input={
                    "query": asset_query,
                    "max_results": config.max_asset_groups_returned,
                    "id": asset_id,
                }
            )
        )
        for asset_id, asset_query in asset_queries.items()
    }
    logger.debug("Launching {} asset query tasks", len(tasks))

    results = {}
    for asset_id, task in tasks.items():
        results[asset_id] = await task

    inlined_storyboard = StoryboardDraft.from_pending(state.pending_storyboard_draft)
    for scene in inlined_storyboard.scenes:
        scene.bac
        for asset in [scene.background] + scene.assets:
            asset_query = asset_queries[asset.id]
            asset_query.results = results[asset.id].results

    return results


workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)
workflow.add_node(init)
workflow.add_node(design_pitch)
workflow.add_node(draft_scenes)
workflow.add_node(generate_queries)

workflow.add_edge(START, "init")
workflow.add_edge("init", "design_pitch")
workflow.add_edge("design_pitch", "draft_scenes")
workflow.add_edge("draft_scenes", "generate_queries")
workflow.add_edge("generate_queries", END)
graph = workflow.compile(name="StoryboardDesigner")
