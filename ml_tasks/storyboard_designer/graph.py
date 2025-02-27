import asyncio
import json
from enum import auto, StrEnum
from typing import Dict, Any, Literal, cast
from uuid import uuid4

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import StreamWriter

from ml_tasks.shared.logging_conf import logger
from ml_tasks.shared.models import AssetCategory, AssetQuery, Asset, AssetGroup
from ml_tasks.shared.utils import (
    inject_config,
    load_chat_model,
    with_msg_phase,
    remove_messages_phase,
    format_raw_response
)
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from ml_tasks.storyboard_designer.file_retrievers import Prompt
from ml_tasks.storyboard_designer.models import (
    StoryboardPlan,
    PendingStoryboardDraft,
    StoryboardDraft,
    FeasibilityAnalysis,
    QueryResult,
    StoryboardDraftScene,
    RewriteAnalysis,
    FinalStoryboard,
)
from ml_tasks.storyboard_designer.state import InputState, OutputState, State
from ml_tasks.storyboard_designer.tools import query_assets
from ml_tasks.storyboard_designer.visualizer import Visualizer
from ml_tasks.shared.client_events import EventProvider


class MessagePhase(StrEnum):
    SYSTEM_PROMPT = auto()
    DESIGN_PITCH = auto()
    DRAFT_SCENES = auto()
    GENERATE_QUERIES = auto()
    INLINE_ASSETS = auto()
    CHECK_FEASIBILITY = auto()
    CHECK_REWRITE = auto()
    REVISE_STORYBOARD = auto()
    FINALIZE_STORYBOARD = auto()


@inject_config(phase=MessagePhase.SYSTEM_PROMPT)
async def init(state: State, config: RunnableConfig, writer: StreamWriter, **kwargs) -> Dict[str, Any]:
    """
    Initialize the agent with a system prompt.
    """
    config = AgentConfiguration.from_runnable_config(config)
    system_prompt: str = config.prompt_renderer.render(
        Prompt.SYSTEM_PROMPT,
        user_prompt=state.user_prompt,
        category_name=state.game_style,
        category_requirements=config.template_manager.get_template(state.game_style),
    )

    system_prompt_message = SystemMessage(content=system_prompt)
    logger.debug(f"Generated system prompt:\n{system_prompt}")

    # Add Langsmith Run ID for debugging to UI
    return {"messages": with_msg_phase([system_prompt_message], kwargs["phase"])}


@inject_config(model=AgentConfiguration.writing_model, phase=MessagePhase.DESIGN_PITCH)
async def design_pitch(
    state: State, config: RunnableConfig, writer: StreamWriter, **kwargs
) -> Dict[str, Any]:
    """
    Generate a design pitch for the user.
    """
    events = EventProvider(writer)
    with events.phase_context("Designing Pitches..."):
        config = AgentConfiguration.from_runnable_config(config)
        pitch_prompt: str = config.prompt_renderer.render(
            Prompt.DESIGN_PITCH, pitch_variations=config.pitch_variations
        )
        new_messages = [HumanMessage(content=pitch_prompt)]
        message_history = state.get_message_history(concat=new_messages)
        model = load_chat_model(kwargs["model"])

        events.add_reasoning(f"Generating {config.pitch_variations} pitches to choose from")
        events.send_fields({
            "Model": kwargs["model"],
            "Number of Pitches": f"{config.pitch_variations}"
        })

        new_messages.append(await model.ainvoke(message_history))
        content = new_messages[-1].content

        events.send_field_from_xml(content, "Pitch", "pitch")
        events.send_field_from_xml(content, "Justification", "justification", expected=1)
        events.send_field_from_xml(content, "Best Pitch", "best_pitch", expected=1)
        logger.debug(f"Generated pitch message:\n{new_messages[-1].content}")

    return {"messages": with_msg_phase(new_messages, kwargs["phase"]), "pitches_generated": 1}


@inject_config(phase=MessagePhase.DRAFT_SCENES, model=AgentConfiguration.writing_model)
async def draft_scenes(
    state: State, config: RunnableConfig, writer: StreamWriter, **kwargs
) -> Dict[str, Any]:
    """
    Draft scenes for the user.
    """
    events = EventProvider(writer)
    with events.phase_context("Drafting Scenes..."):
        events.add_reasoning("Coming up with a set of scenes that suit the pitch.")
        config = AgentConfiguration.from_runnable_config(config)
        scene_prompt: str = config.prompt_renderer.render(Prompt.DRAFT_SCENES)

        new_messages = [HumanMessage(content=scene_prompt)]
        message_history = state.get_message_history(concat=new_messages)
        model = load_chat_model(kwargs["model"]).with_structured_output(
            StoryboardPlan, include_raw=True
        )
        response = await model.ainvoke(message_history)
        response_obj = cast(StoryboardPlan, response['parsed'])

        events.send_fields({
            "Model": kwargs["model"],
            "Storyboard Style": config.storyboard_message_style,
            "Pitch": response_obj.pitch
        })
        events.send_multi_field("Thought", response_obj.thoughts)
        events.send_multi_field("Description Scene", [scene.description for scene in response_obj.scenes])
        events.send_multi_field("Purpose Scene", [scene.purpose for scene in response_obj.scenes])
        events.send_artifact_as_yaml(
            "Storyboard Plan",
            response_obj.dict()
        )

        new_messages.append(format_raw_response(response["raw"], config.storyboard_message_style))

        # Clean up pitch messages
    return {"messages": with_msg_phase(new_messages, kwargs["phase"])}


@inject_config(phase=MessagePhase.GENERATE_QUERIES, model=AgentConfiguration.planning_model)
async def generate_queries(
    state: State, config: RunnableConfig, writer: StreamWriter, **kwargs
) -> Dict[str, Any]:
    """
    Generate queries for the user.
    """
    events = EventProvider(writer)
    with events.phase_context("Generating Semantic Asset Queries..."):
        events.add_reasoning("Trying to figure out which known assets can be adapted to fit storyboard and pitch")
        config = AgentConfiguration.from_runnable_config(config)
        query_prompt: str = config.prompt_renderer.render(
            Prompt.GENERATE_QUERIES, asset_categories=AssetCategory.get_categories(state.game_style)
        )

        new_msgs = [HumanMessage(content=query_prompt)]
        message_history = state.get_message_history(concat=new_msgs)
        model = load_chat_model(kwargs["model"]).with_structured_output(PendingStoryboardDraft)
        response = await model.ainvoke(message_history)
        events.send_fields({
            "Model": kwargs["model"],
        })
        events.send_multi_field("Thought", response.thoughts)

        # Clean up scene messages
        removals = remove_messages_phase(state, MessagePhase.DRAFT_SCENES)

        return {
            "pending_storyboard_draft": response,
            "messages": removals + with_msg_phase(new_msgs, kwargs["phase"]),
        }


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


@inject_config(phase=MessagePhase.INLINE_ASSETS)
async def asset_semantic_search(
    state: State, config: RunnableConfig, writer: StreamWriter, **kwargs
) -> Dict[str, Any]:
    """
    Generate semantic search queries for each pending asset and return a mapping of asset ID to query result.
    """
    events = EventProvider(writer)
    with events.phase_context("Finding Assets via Semantic Search..."):
        config = AgentConfiguration.from_runnable_config(config)
        asset_queries = _gather_pending_assets(state)

        # Create a mapping of asset ID to task
        tasks = {
            asset_id: asyncio.create_task(
                query_assets.ainvoke(
                    input=dict(
                        query=asset_query, max_results=config.max_asset_groups_returned, id=asset_id
                    )
                )
            )
            for asset_id, asset_query in asset_queries.items()
        }
        events.add_reasoning("Running {} semantic queries in parallel".format(len(tasks)))
        logger.debug("Launching {} asset query tasks", len(tasks))

        results = {}
        for asset_id, task in tasks.items():
            results[asset_id] = await task

        events.add_reasoning("Received {} asset query results".format(len(results)))

        inlined_storyboard = StoryboardDraft.from_pending(state.pending_storyboard_draft)
        for scene in inlined_storyboard.scenes:
            scene.background = results[scene.background.query.id]
            scene.assets = [results[asset.query.id] for asset in scene.assets]

        removed = remove_messages_phase(state, MessagePhase.INLINE_ASSETS)
        return {
            "messages": removed,
            "known_assets": results,
            "storyboard_draft": inlined_storyboard,
        }


def inlined_storyboard_msg(
    inlined_storyboard: StoryboardDraft, config: AgentConfiguration
) -> AIMessage:
    def prune_asset(asset: Asset) -> dict:
        # Only include the asset's name and up to the first 10 tags.
        return {"name": asset.name, "tags": asset.tags[: config.max_tags_kept_per_asset]}

    def prune_asset_group(asset_group: AssetGroup) -> dict:
        # Omit the asset group’s path and tags, round confidence, and prune child assets.
        return {
            "name": asset_group.name,
            "confidence": (
                round(asset_group.confidence, 2) if asset_group.confidence is not None else None
            ),
            "children": [prune_asset(child) for child in asset_group.children],
        }

    def prune_query_result(qr: QueryResult) -> dict:
        # Ignore the parent query (and its tags) and only include pruned asset groups.
        return {"results": [prune_asset_group(ag) for ag in qr.results]}

    def prune_scene(scene: StoryboardDraftScene) -> dict:
        return {
            "name": scene.name,
            "description": scene.description,
            "background": prune_query_result(scene.background) if scene.background else None,
            "assets": [prune_query_result(a) for a in scene.assets],
            "decision_points": scene.decision_points,
            "dialogues": scene.dialogues,
            "narration": scene.narration,
        }

    def prune_storyboard(sb: StoryboardDraft) -> dict:
        return {
            "name": sb.name,
            "pitch": sb.pitch,
            "scenes": [prune_scene(scene) for scene in sb.scenes],
        }

    pruned_storyboard = prune_storyboard(inlined_storyboard)
    logger.info("Pruned storyboard: {}", pruned_storyboard)
    # Serialize to a compact JSON string (minimizes extraneous whitespace)
    storyboard_json = json.dumps(pruned_storyboard, separators=(",", ":"))
    raw_message = AIMessage(content=storyboard_json)
    return format_raw_response(raw_message, style=config.storyboard_message_style)


@inject_config(phase=MessagePhase.CHECK_FEASIBILITY, model=AgentConfiguration.planning_model)
async def check_feasibility(
    state: State, config: RunnableConfig, writer: StreamWriter, **kwargs
) -> Dict[str, Any]:
    """
    Check the feasibility of the storyboard draft.
    """
    events = EventProvider(writer)
    with events.phase_context("Checking Feasibility of Storyboard..."):
        events.add_reasoning("I'm evaluating if the returned assets are workable with the storyboard and pitch")
        config = AgentConfiguration.from_runnable_config(config)
        feasibility_prompt: str = config.prompt_renderer.render(Prompt.CHECK_FEASIBILITY)

        raw_storyboard = AIMessage(content=json.dumps(state.storyboard_draft.dict()))
        inline_storyboard_msg = format_raw_response(
            raw_storyboard, style=config.storyboard_message_style
        )
        new_msgs = [HumanMessage(content=feasibility_prompt), inline_storyboard_msg]
        message_history = state.get_message_history(concat=new_msgs)
        model = load_chat_model(kwargs["model"]).with_structured_output(
            FeasibilityAnalysis, include_raw=True
        )

        response = await model.ainvoke(message_history)
        analysis = cast(FeasibilityAnalysis, response["parsed"])

        for category in analysis.category_summaries:
            events.send_field(f"{category.category} Assets Summary", "\n".join(category.summaries))

        events.send_fields({
            "Model": kwargs["model"],
            "Feasibility": "Feasible" if analysis.is_feasible else "Infeasible"
        })
        events.send_multi_field("Thought", analysis.thoughts)
        events.send_multi_field("Decision Reason", analysis.reasons)
        new_msgs.append(format_raw_response(response["raw"], style=config.storyboard_message_style))

        return {
            "messages": with_msg_phase(new_msgs, kwargs["phase"]),
            "draft_feasibility": response["parsed"],
        }


@inject_config(phase=MessagePhase.CHECK_REWRITE, model=AgentConfiguration.planning_model)
async def check_rewrite(state: State, config: RunnableConfig, writer: StreamWriter, **kwargs) -> Dict[str, Any]:
    """
    Rewrite the storyboard based on the feasibility check.
    """
    events = EventProvider(writer)
    with events.phase_context("Checking Rewrite Feasibility..."):
        events.add_reasoning("I'm checking to see if we can rewrite the storyboard to fit the assets. "
                             "If not, we should start over.")

        config = AgentConfiguration.from_runnable_config(config)
        rewrite_prompt = config.prompt_renderer.render(Prompt.CHECK_REWRITE)

        model = load_chat_model(kwargs["model"]).with_structured_output(
            RewriteAnalysis, include_raw=True
        )
        rewrite_prompt = [HumanMessage(content=rewrite_prompt)]
        message_history = state.get_message_history(concat=rewrite_prompt)
        rewrite_analysis = await model.ainvoke(message_history)
        new_messages = [
            format_raw_response(rewrite_analysis["raw"], style=config.storyboard_message_style)
        ]

        analysis = cast(RewriteAnalysis, rewrite_analysis["parsed"])
        events.send_fields({
            "Model": kwargs["model"],
            "Rewrite Feasibility": "Feasible" if analysis.is_feasible else "Infeasible",
        })
        events.send_multi_field("Thought", analysis.thoughts)

        events.send_multi_field("Decision Reason", analysis.reasons)
        events.send_artifact_as_yaml("Rewritten Storyboard", analysis.storyboard_plan.dict())

        return {
            "rewrite_feasibility": rewrite_analysis['parsed'],
            "messages": new_messages
        }


@inject_config(phase=MessagePhase.FINALIZE_STORYBOARD, model=AgentConfiguration.planning_model)
async def finalize_storyboard(state: State, config: RunnableConfig, writer: StreamWriter, **kwargs) -> Dict[str, Any]:
    """
    Finalize the storyboard.
    """
    events = EventProvider(writer)
    with events.phase_context("Generating Storyboard..."):
        events.add_reasoning("Deciding which assets to assign to each scene")
        config = AgentConfiguration.from_runnable_config(config)
        finalize_prompt = config.prompt_renderer.render(
            Prompt.FINALIZE_STORYBOARD,
            known_assets=state.known_assets,
        )

        model = load_chat_model(kwargs["model"]).with_structured_output(FinalStoryboard)
        new_messages = [HumanMessage(content=finalize_prompt)]
        message_history = state.get_message_history(concat=new_messages)
        storyboard = await model.ainvoke(message_history)
        events.send_fields({
            "Model": kwargs["model"],
            "Pitch": storyboard.storyboard.pitch,
        })
        events.send_multi_field("Thought", storyboard.thoughts)
        events.send_artifact_as_yaml("Final Storyboard", storyboard.storyboard.dict())
        return {
            "storyboard": storyboard.storyboard,
        }


async def visualize_storyboard(state: State, config: RunnableConfig, writer: StreamWriter) -> Dict[str, Any]:
    """
    Visualize the storyboard.
    """
    events = EventProvider(writer)
    with events.phase_context("Visualizing Storyboard..."):
        config = AgentConfiguration.from_runnable_config(config)
        visualizer = Visualizer(state.storyboard, config)
        url = visualizer.visualize()
        events.send_artifact("Storyboard Visualization", url, "text/plain")
    return {"mood_board_url": ""}


async def route_after_feasibility_check(
    state: State,
) -> Literal["check_rewrite", "finalize_storyboard"]:
    """
    Route the graph based on the feasibility check.
    """
    if not state.draft_feasibility.is_feasible:
        logger.info("Storyboard is not feasible, routing to design pitch to try again")
        return "check_rewrite"

    logger.info("Storyboard is feasible, routing to finalize storyboard")
    return "finalize_storyboard"


async def route_after_rewrite_check(state: State) -> Literal["design_pitch", "finalize_storyboard"]:
    """
    Route the graph based on the rewrite check.
    """
    if state.rewrite_feasibility.is_feasible:
        return "finalize_storyboard"
    return "design_pitch"


workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)
workflow.add_node(init)
workflow.add_node(design_pitch)
workflow.add_node(draft_scenes)
workflow.add_node(generate_queries)
workflow.add_node(asset_semantic_search)
workflow.add_node(check_feasibility)
workflow.add_node(check_rewrite)
workflow.add_node(finalize_storyboard)
workflow.add_node(visualize_storyboard)

workflow.add_edge(START, "init")
workflow.add_edge("init", "design_pitch")
workflow.add_edge("design_pitch", "draft_scenes")
workflow.add_edge("draft_scenes", "generate_queries")
workflow.add_edge("generate_queries", "asset_semantic_search")
workflow.add_edge("asset_semantic_search", "check_feasibility")
workflow.add_conditional_edges("check_feasibility", route_after_feasibility_check)
workflow.add_conditional_edges("check_rewrite", route_after_rewrite_check)
workflow.add_edge("finalize_storyboard", "visualize_storyboard")
workflow.add_edge("visualize_storyboard", END)
graph = workflow.compile(name="StoryboardDesigner")
