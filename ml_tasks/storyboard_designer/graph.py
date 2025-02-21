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


def render_prompt(
    *,
    prompt: Prompt,
    state: State,
    config: AgentConfiguration,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    logger.debug("Entering render_prompt with prompt: {} and state: {}", prompt, state)
    # General default params
    params = {
        "game_style": state.game_style,
        "ad_requirements": config.template_manager.get_template(state.game_style),
        "asset_categories": AssetCategory.get_categories(state.game_style),
        "pitch": state.user_prompt
    }
    if extra_params:
        params.update(extra_params)
    try:
        rendered = config.prompt_renderer.render(prompt, **params)
        logger.debug("Rendered prompt: {}", rendered)
        return rendered
    except Exception as e:
        logger.exception("Error in render_prompt: {}", e)
        raise


async def call_model(
    model_key: str,
    config: AgentConfiguration,
    messages: List[Any],
    output_cls: type,
    state: Optional[State] = None,
) -> Dict[str, Any]:
    logger.info("Calling model '{}' with {} messages", model_key, len(messages))
    try:
        model = load_chat_model(getattr(config, model_key)).with_structured_output(output_cls, include_raw=True)
        response = cast(Dict[str, Any], await model.ainvoke(messages))
        logger.debug("Received response from model '{}': {}", model_key, response)
        if state and state.storyboard and getattr(config, "persistent_planning_context", False):
            response["parsed"].merge_thoughts(state.storyboard)
            logger.debug("Merged thoughts from storyboard into model response")
        return response
    except Exception as e:
        logger.exception("Error calling model '{}': {}", model_key, e)
        raise


async def draft_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Drafting storyboard with state id: {}", id(state))
    try:
        conf = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(prompt=Prompt.DRAFT_STORYBOARD, state=state, config=conf)
        logger.debug("Draft storyboard prompt: {}", prompt)
        # Append a separate message with the user prompt.
        messages = [HumanMessage(content=prompt)]
        logger.debug("Draft storyboard messages count: {}", len(messages))
        response = cast(StoryboardDraftResult,
                        await call_model("writing_model", conf, messages, StoryboardDraftResult))
        pending_queries = list(response["parsed"].get_asset_queries())
        logger.info("Draft storyboard produced {} pending queries", len(pending_queries))
        return {"pending_queries": pending_queries}
    except Exception as e:
        logger.exception("Error in draft_storyboard: {}", e)
        raise


def build_retrieved_assets_msg(state: State, config: AgentConfiguration) -> AIMessage:
    logger.debug("Building retrieved assets message for state id: {}", id(state))
    formatted_query_results = []
    for results in state.query_results:
        preserved_tags = results.query.tags[-config.max_query_tags_preserved:]
        r = {
            "query": {"cat": results.query.category.name, "search_term": " ".join(preserved_tags)},
            "results": [],
        }
        for result in results.results:
            res_entry = {
                "name": result.name,
                "confidence": round(result.confidence, 3),
                "children": {},
            }
            for asset in result.children:
                res_entry["children"][asset.name] = " ".join(asset.tags[:config.max_result_tags_preserved])
            r["results"].append(res_entry)
        formatted_query_results.append(r)

    message = f"""
    Verified assets:

    ```json
    {json.dumps(formatted_query_results, indent=2)}
    ```
    """
    logger.debug("Built retrieved assets message: {}", message)
    return AIMessage(content=textwrap.dedent(message))


async def retrieve_assets_embeddings(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Retrieving assets embeddings for state id: {}", id(state))
    try:
        if not state.pending_queries:
            logger.info("No pending queries found")
            return {}

        configuration = AgentConfiguration.from_runnable_config(config)
        tasks = [
            query_assets.ainvoke(input={"query": query, "max_results": configuration.assets_returned})
            for query in state.pending_queries
        ]
        logger.debug("Launching {} asset query tasks", len(tasks))
        results = await asyncio.gather(*tasks)
        state.query_results.extend(results)
        logger.info("Retrieved {} asset query results", len(results))

        message = build_retrieved_assets_msg(state, configuration)

        if state.storyboard:
            state.storyboard.clear_asset_queries()
            logger.debug("Cleared asset queries from storyboard")

        return {
            "query_results": state.query_results,
            "pending_queries": [],
            "query_message": message,
            "storyboard": state.storyboard,
        }
    except Exception as e:
        logger.exception("Error in retrieve_assets_embeddings: {}", e)
        raise


async def rewrite_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Rewriting storyboard for state id: {}", id(state))
    try:
        conf = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(prompt=Prompt.REWRITE_STORYBOARD, state=state, config=conf,
                               extra_params={"pitch": state.user_prompt})
        logger.debug("Rewrite storyboard prompt: {}", prompt)
        messages = [HumanMessage(content=prompt)] + [state.query_message]
        logger.debug("Rewrite storyboard messages count: {}", len(messages))
        response = cast(Storyboard, await call_model("writing_model", conf, messages, Storyboard, state))
        logger.info("Rewrite storyboard completed")
        return {"storyboard": response["parsed"]}
    except Exception as e:
        logger.exception("Error in rewrite_storyboard: {}", e)
        raise


async def evaluate_assets(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Evaluating assets for state id: {}", id(state))
    try:
        conf = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(prompt=Prompt.EVALUATE_ASSETS, state=state, config=conf)
        logger.debug("Evaluate assets prompt: {}", prompt)
        messages = [HumanMessage(content=prompt)] + [state.query_message, state.storyboard.to_message()]
        response = await load_chat_model(conf.writing_model).ainvoke(messages)

        return {
            "evaluate_assets_message": response,
        }
    except Exception as e:
        logger.exception("Error in evaluate_assets: {}", e)
        raise


async def validate_storyboard(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Validating storyboard for state id: {}", id(state))
    try:
        conf = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(prompt=Prompt.VALIDATE_STORYBOARD, state=state, config=conf,
                               extra_params={"pitch": state.user_prompt})
        logger.debug("Validate storyboard prompt: {}", prompt)
        messages = [HumanMessage(content=prompt)] + [state.storyboard.to_message()]
        model = load_chat_model(conf.writing_model)
        response = await model.ainvoke(messages)

        return {
            "validate_storyboard_message": response,
            "validation_loop": True,
        }
    except Exception as e:
        logger.exception("Error in validate_storyboard: {}", e)
        raise


async def validate_assets(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Validating assets for state id: {}", id(state))
    try:
        conf = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(
            prompt=Prompt.VALIDATE_ASSETS,
            state=state,
            config=conf,
            extra_params={"query_results": state.query_results}
        )
        logger.debug("Validate assets prompt: {}", prompt)
        messages = [HumanMessage(content=prompt)] + [state.validate_storyboard_message, state.storyboard.to_message()]
        response = cast(Storyboard, await call_model("planning_model", conf, messages, Storyboard, state))
        logger.info("Rewrite storyboard completed")
        return {"storyboard": response["parsed"], "pending_queries": list(state.storyboard.get_asset_queries())}
    except Exception as e:
        logger.exception("Error in validate_assets: {}", e)
        raise


async def integrate_assets(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    logger.info("Integrating assets for state id: {}", id(state))
    try:
        configuration = AgentConfiguration.from_runnable_config(config)
        prompt = render_prompt(prompt=Prompt.INTEGRATE_ASSETS, state=state, config=configuration,
                               extra_params={"pitch": state.user_prompt})
        logger.debug("Integrate assets prompt: {}", prompt)
        messages = [HumanMessage(content=prompt)] + [state.evaluate_assets_message, state.validate_storyboard_message,
                                                     state.storyboard.to_message()]

        response = cast(Storyboard, await call_model("planning_model", configuration, messages, Storyboard, state))
        logger.info("Assets integration completed")
        logger.debug("Pending queries: {}", response["parsed"].get_asset_queries())
        return {"storyboard": response["parsed"], "messages": [response["raw"]],
                "pending_queries": list(response["parsed"].get_asset_queries())}
    except Exception as e:
        logger.exception("Error in integrate_assets: {}", e)
        raise


async def route_storyboard_finalized(state: State) -> Literal['__end__', 'retrieve_assets_embeddings']:
    logger.info("Routing storyboard finalization; final status: {}", getattr(state.storyboard, 'final', None))
    try:
        if state.storyboard.final:
            logger.info("Storyboard finalized. Ending workflow.")
            return END
        logger.info("Storyboard not finalized. Routing to 'retrieve_assets_embeddings'.")
        return "retrieve_assets_embeddings"
    except Exception as e:
        logger.exception("Error in route_storyboard_finalized: {}", e)
        raise


async def route_embeddings_call(
    state: State, *, config: Optional[RunnableConfig] = None
) -> Literal['rewrite_storyboard', 'evaluate_assets']:
    logger.info("Routing embeddings call; validation_loop: {}", state.validation_loop)
    try:
        if state.validation_loop:
            logger.info("Validation loop active. Routing to 'integrate_assets'.")
            return 'evaluate_assets'
        logger.info("No validation loop. Routing to 'rewrite_storyboard'.")
        return 'rewrite_storyboard'
    except Exception as e:
        logger.exception("Error in route_embeddings_call: {}", e)
        raise


# --- Build the workflow graph ---
logger.info("Building the workflow graph for StoryboardDesigner")
workflow = StateGraph(State, input=InputState, output=OutputState, config_schema=AgentConfiguration)

# Add all nodes
workflow.add_node(draft_storyboard)
workflow.add_node(retrieve_assets_embeddings)
workflow.add_node(rewrite_storyboard)
workflow.add_node(validate_storyboard)
workflow.add_node(integrate_assets)
workflow.add_node(validate_assets)
workflow.add_node(evaluate_assets)
logger.debug("Added nodes to the workflow graph")

# Connect the graph
workflow.add_edge(START, "draft_storyboard")
workflow.add_edge("draft_storyboard", "retrieve_assets_embeddings")
workflow.add_conditional_edges("retrieve_assets_embeddings", route_embeddings_call)
workflow.add_edge("rewrite_storyboard", "validate_storyboard")
workflow.add_edge("validate_storyboard", "validate_assets")
workflow.add_conditional_edges("validate_assets", route_storyboard_finalized)
workflow.add_edge("integrate_assets", "validate_storyboard")
workflow.add_edge("evaluate_assets", "integrate_assets")
logger.info("Connected nodes in the workflow graph")

graph = workflow.compile(name="StoryboardDesigner")
logger.info("Compiled workflow graph 'StoryboardDesigner'")
