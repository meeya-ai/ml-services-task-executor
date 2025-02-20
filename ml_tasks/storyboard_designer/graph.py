import asyncio
import json
import textwrap
from typing import Any, Dict, Optional, cast, Literal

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


async def draft_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    conf = AgentConfiguration.from_runnable_config(config)
    prompt = conf.prompt_renderer.render(
        Prompt.DRAFT_STORYBOARD,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=conf.template_manager.get_template(state.game_style),
        asset_categories=AssetCategory.get_categories(state.game_style),
    )

    messages = [HumanMessage(content=prompt)] + state.messages
    user_prompt = [HumanMessage(content="User Ad Prompt: {user_prompt}".format(user_prompt=state.user_prompt))]
    messages += user_prompt

    model = load_chat_model(conf.writing_model).with_structured_output(StoryboardDraftResult,
                                                                       include_raw=True)
    response = cast(StoryboardDraftResult, await model.ainvoke(messages))

    return {"pending_queries": list(response['parsed'].get_asset_queries())}


def build_retrieved_assets_msg(state: State, config: AgentConfiguration) -> AIMessage:
    formatted_query_results = []

    for results in state.query_results:
        preserved_tags = results.query.tags[-config.max_query_tags_preserved:]
        r = dict(q={"cat": results.query.category.name, "tags": " ".join(preserved_tags)}, res=[])

        for result in results.results:
            r['res'].append({
                "name": result.name,
                "conf": round(result.confidence, 3),
                "children": {}
            })

            for asset in result.children:
                r['res'][-1]["children"][asset.name] = " ".join(asset.tags[:config.max_result_tags_preserved]),

        formatted_query_results.append(r)

    message = f"""
    Retrieved assets:
    Child format: <child name>: <tags>

    ```json
    {json.dumps(formatted_query_results, indent=2)}
    ```
    """

    return AIMessage(content=textwrap.dedent(message))


async def retrieve_assets_embeddings(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    if not state.pending_queries:
        return {}

    configuration = AgentConfiguration.from_runnable_config(config)

    tasks = [
        query_assets.ainvoke(input={"query": query, "max_results": configuration.assets_returned})
        for query in state.pending_queries
    ]

    results = await asyncio.gather(*tasks)
    state.query_results.extend(results)

    message = build_retrieved_assets_msg(state, configuration)

    if state.storyboard:
        state.storyboard.clear_asset_queries()

    return {"query_results": state.query_results, "pending_queries": [], "query_message": message,
            "storyboard": state.storyboard}


async def rewrite_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    conf = AgentConfiguration.from_runnable_config(config)
    prompt = conf.prompt_renderer.render(
        Prompt.DRAFT_STORYBOARD,
        pitch=state.user_prompt,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=conf.template_manager.get_template(state.game_style),
        asset_categories=AssetCategory.get_categories(state.game_style),
    )

    messages = [HumanMessage(content=prompt)] + [state.query_message] + state.messages
    model = (load_chat_model(conf.writing_model).with_structured_output(Storyboard, include_raw=True))
    response = cast(Storyboard, await model.ainvoke(messages))

    if state.storyboard and conf.persistent_planning_context:
        response['parsed'].merge_thoughts(state.storyboard)

    return {"storyboard": response['parsed']}


async def validate_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    conf = AgentConfiguration.from_runnable_config(config)
    prompt = conf.prompt_renderer.render(
        Prompt.VALIDATE_STORYBOARD,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=conf.template_manager.get_template(state.game_style),
        pitch=state.user_prompt,
    )

    current_storyboard = AIMessage(content=f"Current Storyboard:\n{state.storyboard.model_dump_json(indent=2)}")
    messages = [HumanMessage(content=prompt)] + state.messages + [current_storyboard]
    model = (load_chat_model(conf.planning_model)
             .with_structured_output(Storyboard, include_raw=True))

    response = cast(Storyboard, await model.ainvoke(messages))

    if conf.persistent_planning_context:
        response['parsed'].merge_thoughts(state.storyboard)

    return {
        "storyboard": response['parsed'],
        "pending_queries": list(response['parsed'].get_asset_queries()),
        "validation_loop": True
    }


async def integrate_assets(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    configuration = AgentConfiguration.from_runnable_config(config)
    prompt = configuration.prompt_renderer.render(
        Prompt.INTEGRATE_ASSETS,
        game_style=state.game_style,
        length=state.ad_length_secs,
        ad_requirements=configuration.template_manager.get_template(state.game_style),
        pitch=state.user_prompt,
    )

    current_storyboard = AIMessage(content=f"Current Storyboard:\n{state.storyboard.model_dump_json(indent=2)}")
    messages = [HumanMessage(content=prompt)] + [state.query_message, current_storyboard]
    model = (load_chat_model(configuration.planning_model)
             .with_structured_output(Storyboard, include_raw=True))

    response = cast(Storyboard, await model.ainvoke(messages))

    if configuration.persistent_planning_context:
        response['parsed'].merge_thoughts(state.storyboard)

    return {"storyboard": response['parsed'], "messages": [response['raw']]}


async def route_storyboard_finalized(state: State) -> Literal['__end__', 'retrieve_assets_embeddings']:
    """Route the flow based on the storyboard being finalized."""
    if state.storyboard.final:
        return END
    return "retrieve_assets_embeddings"


async def route_embeddings_call(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Literal['rewrite_storyboard', 'integrate_assets']:
    """Route the flow based on the validation loop."""
    if state.validation_loop:
        return 'integrate_assets'
    return 'rewrite_storyboard'


# --- Build the workflow graph ---
workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)

# Add all nodes
workflow.add_node(draft_storyboard)
workflow.add_node(retrieve_assets_embeddings)
workflow.add_node(rewrite_storyboard)
workflow.add_node(validate_storyboard)
workflow.add_node(integrate_assets)
# Connect the graph
workflow.add_edge(START, "draft_storyboard")
workflow.add_edge("draft_storyboard", "retrieve_assets_embeddings")
workflow.add_conditional_edges("retrieve_assets_embeddings", route_embeddings_call)
workflow.add_edge("rewrite_storyboard", "validate_storyboard")
workflow.add_conditional_edges("validate_storyboard", route_storyboard_finalized)
workflow.add_edge("integrate_assets", "validate_storyboard")
graph = workflow.compile(name="StoryboardDesigner")
