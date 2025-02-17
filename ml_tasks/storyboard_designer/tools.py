import os
from typing import List

from ml_tasks.shared.models import AssetQuery
from ml_tasks.storyboard_designer.create_embedding import AssetEmbedder
from ml_tasks.storyboard_designer.models import QueryResult

embedder = AssetEmbedder()


async def query_assets(
    queries: List[AssetQuery],
) -> List[QueryResult]:
    """
    Query assets in batch to confirm their existence or find alternatives.

    Args:
        queries (List[AssetQuery]): A list of asset queries, each specifying a category and tags.
        Should include all queries needed across the storyboard batched into one call.
    """
    results = []
    for query in queries:
        print(f"Searching for {query.category} with tags {query.tags}")
        top_k_list = embedder.query_asset_from_prompt(query.category, " ".join(query.tags), 3)
        for asset_group in top_k_list:
            asset_group.path = None
            asset_group.children = []
        results.append(QueryResult(query=query, results=top_k_list))

    return results
