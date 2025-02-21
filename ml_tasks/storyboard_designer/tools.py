import os
from typing import List

from langchain_core.tools import tool

from ml_tasks.shared.models import AssetQuery
from ml_tasks.storyboard_designer.create_embedding import AssetEmbedder
from ml_tasks.storyboard_designer.models import QueryResult

embedder = AssetEmbedder()


@tool
async def query_assets(
    query: AssetQuery,
    max_results: int = 3
) -> QueryResult:
    """
    Find assets with highest similarity via tag search, by decreasing order of tag importance.
    :param query: AssetQuery object containing the category and tags to search for.
    :param max_results: Maximum number of results to return.
    :return: QueryResult object containing the query and the top 3 asset groups.
    """
    top_k_list = embedder.query_asset_from_prompt(query.category, " ".join(query.tags), max_results)
    return QueryResult(query=query, results=top_k_list)
