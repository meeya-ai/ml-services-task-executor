import json
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from ml_tasks.shared.models import Asset, AssetCategory, AssetCategoryType, AssetGroup


class AssetEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the AssetEmbedder with the specified Sentence Transformer model.

        Parameters:
            model_name (str): The name of the Sentence Transformer model to use.
        """
        self.model = SentenceTransformer(model_name)

    def weighted_embedding(self, word_list: List[str]):
        alpha = 0.5
        positions = np.arange(len(word_list))
        weights = np.exp(-alpha * positions)
        weights /= np.sum(weights)

        word_embeddings = self.model.encode(word_list)
        weighted_embedding = np.zeros(word_embeddings.shape[1])
        for i, (weight, embedding) in enumerate(zip(weights, word_embeddings)):
            weighted_embedding += weight * embedding
        return weighted_embedding

    def query_asset_from_prompt(
        self, asset_class: AssetCategoryType, prompt: str, count: int
    ) -> List[AssetGroup]:
        """
        Find the assets with highest similarity, across desc search and tag search.

        Parameters:
            asset_class (AssetCategoryType): The asset category to query.
            prompt (str): The text prompt to embed and query against.
            count (int): The number of top assets to return.

        Returns:
            List[Tuple[Asset, float]]: A list of tuples containing the Asset object and its combined cosine similarity score.
        """
        print("F" * 40)
        file_path = (
            f"ml_tasks/storyboard_designer/embeddings/{asset_class.name}_claude_tags_emb.json"
        )
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            assets_groups = json.load(f)

        query_embedding = self.weighted_embedding(prompt.split(" "))
        query_vec = np.array(query_embedding)

        def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
            return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)

        result_list = []
        visualize_list = []

        # group_confidence = max(asset_confidence)
        for asset_group in assets_groups:
            group_max = 0
            best_fit_asset = None
            for asset_dict in asset_group["children"]:
                tag_emb = np.array(asset_dict.get("tag_embedding", []))
                tag_sim = cosine_similarity(query_vec, tag_emb)
                if tag_sim > group_max:
                    group_max = tag_sim
                    best_fit_asset = Asset(**asset_dict)
            asset_group_obj = AssetGroup(**asset_group)
            asset_group_obj.confidence = group_max
            result_list.append(asset_group_obj)
            visualize_list.append((asset_group_obj, best_fit_asset))
        visualize_list.sort(key=lambda result: result[0].confidence, reverse=True)
        result_list.sort(key=lambda group: group.confidence, reverse=True)

        return result_list[:count]


if __name__ == "__main__":
    embedder = AssetEmbedder()
