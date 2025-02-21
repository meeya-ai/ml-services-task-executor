import os
import pathlib
import tempfile
import uuid
from typing import Dict, List, Tuple

import boto3
import graphviz
from PIL import Image, ImageDraw, ImageFont

from ml_tasks.shared.models import Storyboard, StoryboardScene
from ml_tasks.storyboard_designer.configuration import AgentConfiguration

DATA_PATH = './choices-assets-categorized-v2'


class Visualizer:
    def __init__(self, storyboard: Storyboard, config: AgentConfiguration):
        self.storyboard = storyboard
        self.config = config
        self.output_file: pathlib.Path = pathlib.Path(
            tempfile.NamedTemporaryFile(
                suffix=".png", delete=False
            ).name)

    def create_asset_grid(self, scene: StoryboardScene, max_width: int = 800, max_height: int = 600) -> Image.Image:
        """
        Creates a grid of assets for a given scene with improved aesthetics.
        Assets are displayed in bordered cells with margins for a cleaner look.
        """
        assets = list(scene.get_verified_assets())
        if not assets:
            return Image.new('RGB', (max_width, 100), 'white')

        num_assets = len(assets)
        grid_cols = min(3, num_assets)  # Maximum 3 columns
        grid_rows = (num_assets + grid_cols - 1) // grid_cols

        # Define margin between cells
        margin = 10
        # Calculate each cell's width and height accounting for margins
        cell_width = (max_width - (grid_cols + 1) * margin) // grid_cols
        cell_height = (max_height - (grid_rows + 1) * margin) // grid_rows

        grid_width = max_width
        grid_height = (cell_height * grid_rows) + (margin * (grid_rows + 1))

        grid_image = Image.new('RGB', (grid_width, grid_height), 'white')
        draw = ImageDraw.Draw(grid_image)

        for idx, asset in enumerate(assets):
            row = idx // grid_cols
            col = idx % grid_cols

            # Determine the top-left coordinates for this cell
            cell_x = margin + col * (cell_width + margin)
            cell_y = margin + row * (cell_height + margin)

            # Load asset image
            if asset.name.endswith('.png') or asset.name.endswith('.jpg'):
                asset_path = os.path.join(DATA_PATH, asset.category, asset.name)
            else:
                asset_path = os.path.join(DATA_PATH, asset.category, asset.name, asset.child_name)
            try:
                img = Image.open(asset_path)
                img = img.convert('RGB')
            except Exception as e:
                # Create a placeholder if image cannot be loaded
                img = Image.new('RGB', (cell_width, cell_height), 'gray')

            # Resize the asset to fit within the cell (leaving some padding)
            padding = 10
            img.thumbnail((cell_width - padding, cell_height - padding), Image.Resampling.LANCZOS)

            # Calculate the offset to center the image within the cell
            offset_x = cell_x + (cell_width - img.width) // 2
            offset_y = cell_y + (cell_height - img.height) // 2
            grid_image.paste(img, (offset_x, offset_y))

            # Draw a subtle border around each cell
            border_color = "black"
            draw.rectangle(
                [cell_x, cell_y, cell_x + cell_width, cell_y + cell_height],
                outline=border_color,
                width=2
            )

        return grid_image

    def create_scene_node(self, scene: StoryboardScene) -> Tuple[str, str]:
        """
        Creates an image for a scene node with a styled header and asset grid.
        Returns the scene name and the file path of the generated image.
        """
        # Header configuration for the scene title
        header_height = 60
        header_bg_color = (173, 216, 230)  # A light blue shade

        # Generate the asset grid first so we know its height
        asset_grid = self.create_asset_grid(scene)
        total_height = header_height + asset_grid.height
        node_img = Image.new('RGB', (800, total_height), 'white')
        draw = ImageDraw.Draw(node_img)

        # Draw the header background
        draw.rectangle([0, 0, 800, header_height], fill=header_bg_color)

        # Try to load a nicer font; fallback to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 28)
        except Exception:
            font = ImageFont.load_default()

        # Center the scene title text in the header
        text = scene.name
        text_height = 28
        text_width = draw.textlength(text, font)
        text_x = (800 - text_width) // 2
        text_y = (header_height - text_height) // 2
        draw.text((text_x, text_y), text, fill="black", font=font)

        # Paste the asset grid below the header
        node_img.paste(asset_grid, (0, header_height))

        # Save the composed scene node image to a temporary file
        tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        node_img.save(tmp_file, format="PNG")
        tmp_file_path = tmp_file.name
        tmp_file.close()

        return scene.name, tmp_file_path

    def build_scene_graph(self) -> Dict[str, List[str]]:
        """Builds a graph representation of scene transitions."""
        graph = {}
        for scene in self.storyboard.scenes:
            graph[scene.name] = scene.outgoing_scenes
        return graph

    def find_root_scenes(self, graph: Dict[str, List[str]]) -> List[str]:
        """Finds scenes that have no incoming edges (root scenes)."""
        all_scenes = set(graph.keys())
        has_incoming = set()
        for outgoing in graph.values():
            has_incoming.update(outgoing)
        return list(all_scenes - has_incoming)

    def visualize(self) -> str:
        """Creates a visualization of the storyboard and returns the uploaded URL."""
        dot = graphviz.Digraph(comment=f'Storyboard: {self.storyboard.name}')
        dot.attr(rankdir='LR')

        # Create scene nodes and edges
        scene_graph = self.build_scene_graph()
        scene_map = {scene.name: scene for scene in self.storyboard.scenes}

        root_scenes = self.find_root_scenes(scene_graph)
        assert len(root_scenes) == 1, "Storyboard must have exactly one root scene"
        root_scene = root_scenes[0]

        # Add all scene nodes with the improved image nodes
        for scene_name, scene in scene_map.items():
            node_name, node_image = self.create_scene_node(scene)
            dot.node(node_name, "", image=node_image)

        # Add scene transitions as edges
        for scene_name, outgoing in scene_graph.items():
            for target in outgoing:
                dot.edge(scene_name, target)

        # Save the graph to a temporary file
        dot.render(str(self.output_file.with_suffix('')), format='png', cleanup=True)

        # Upload the image and return its URL
        url = self.upload_image()
        self.cleanup()
        return url

    def upload_image(self):
        """
        Uploads the generated image to S3 as a public object.
        """
        run_id = str(uuid.uuid4().hex)
        s3_client = boto3.client("s3")
        s3_client.upload_file(
            str(self.output_file.absolute()),
            self.config.s3_storyboard_bucket,
            f"uploads/{run_id}.png",
            )

        uploaded_url = f"https://{self.config.s3_storyboard_bucket}.s3.amazonaws.com/uploads/{run_id}.png"
        return uploaded_url

    def cleanup(self):
        # Clean up temporary files if needed
        # pass
        self.output_file.unlink(missing_ok=True)
