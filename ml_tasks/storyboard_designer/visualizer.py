import pathlib
import tempfile
from typing import Dict, List, Tuple
import graphviz
from PIL import Image, ImageDraw, ImageFont
import io
import os
import json
import boto3
from ml_tasks.shared.models import Storyboard, StoryboardScene, AssetRef, SceneDialog
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from langsmith.run_helpers import get_current_run_tree
from paths import DATA_PATH

class Visualizer:
    def __init__(self, storyboard: Storyboard, config: AgentConfiguration):
        self.storyboard = storyboard
        self.config = config
        self.output_file: pathlib.Path = pathlib.Path(
            tempfile.NamedTemporaryFile(
                suffix=".png", delete=False
            ).name)
        
    def create_asset_grid(self, scene: StoryboardScene, max_width: int = 800, max_height: int = 600) -> Image.Image:
        """Creates a grid of assets for a given scene."""
        if not scene.verified_assets:
            return Image.new('RGB', (max_width, 100), 'white')
        
        # create grid
        num_assets = len(scene.verified_assets)
        grid_cols = min(3, num_assets)  # Max 3 columns
        grid_rows = (num_assets + grid_cols - 1) // grid_cols
        asset_width = max_width // grid_cols
        asset_height = min(max_height // grid_rows, asset_width)  
        grid_image = Image.new('RGB', (max_width, asset_height * grid_rows), 'white')
        
        # place assets
        for idx, asset in enumerate(scene.verified_assets):
            row = idx // grid_cols
            col = idx % grid_cols
            
            # Load and resize asset image
            if asset.name.endswith('.png') or asset.name.endswith('.jpg'):
                asset_path = os.path.join(DATA_PATH, asset.category, asset.name)
            else:
                asset_path = os.path.join(DATA_PATH, asset.category, asset.name, asset.child_name)
            img = Image.open(asset_path)
            img = img.convert('RGB')
            img.thumbnail((asset_width, asset_height), Image.Resampling.LANCZOS)
            
            # Calculate centering position
            x_offset = col * asset_width + (asset_width - img.width) // 2
            y_offset = row * asset_height + (asset_height - img.height) // 2
            grid_image.paste(img, (x_offset, y_offset))
        
        return grid_image

    def create_scene_node(self, scene: StoryboardScene) -> Tuple[str, bytes]:
        """Creates an image for a scene node with title and asset grid."""
        # Create title
        title_height = 40
        img = Image.new('RGB', (800, 640 + title_height), 'white')
        draw = ImageDraw.Draw(img)
        
        # Draw title and grid
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()
        draw.rectangle([0, 0, 800, title_height], fill='white', outline='black')
        draw.text((10, 10), scene.name, fill='black', font=font)
        asset_grid = self.create_asset_grid(scene)
        img.paste(asset_grid, (0, title_height))
        
        # Convert to bytes
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        return scene.name, img_byte_arr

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
        
        # Add all scene nodes
        for scene_name, scene in scene_map.items():
            node_name, node_image = self.create_scene_node(scene)
            dot.node(node_name, "", image=node_image)
        
        # Add edges
        for scene_name, outgoing in scene_graph.items():
            for target in outgoing:
                dot.edge(scene_name, target)
        
        # Save to temporary file
        dot.render(str(self.output_file.with_suffix('')), format='png', cleanup=True)
        
        # Upload and return URL
        url = self.upload_image()
        self.cleanup()
        return url
    
    def upload_image(self):
        run_id = get_current_run_tree().id
        s3_client = boto3.client("s3")
        s3_client.upload_file(
            str(self.output_file.absolute()),
            self.config.s3_storyboard_bucket,
            f"uploads/{run_id}.png",
        )

        uploaded_url = f"https://{self.config.s3_storyboard_bucket}.s3.amazonaws.com/uploads/{run_id}.png"
        return uploaded_url

    def cleanup(self):
        self.output_file.unlink(missing_ok=True)

def example():
    # Create sample storyboard data
    storyboard = Storyboard(
        name="Hidden Object Adventure",
        final=True,
        description="etc",
        thoughts=["etc"],
        scenes=[
            StoryboardScene(
                name="Bedroom Scene",
                description="etc",
                outgoing_scenes=["Investigation Scene"],
                verified_assets=[
                    AssetRef(category="backgrounds", name="INT_WOODEN_HOME_BEDROOM", child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg"),
                    AssetRef(category="still_characters", name="crimes_of_passion_asian", child_name="trystan_female_asian-neutral.png"),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png")
                ],
                dialogues=[
                    SceneDialog(character="trystan_female_asian-neutral.png", text="I hear a bang on the door.")
                ],
                narration="etc"
            ),
            StoryboardScene(
                name="Investigation Scene",
                description="Dense vegetation surrounds our hero",
                outgoing_scenes=["Result 1", "Result 2"],
                verified_assets=[
                    AssetRef(category="backgrounds", name="INT_WOODEN_HOME_BEDROOM", child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg"),
                    AssetRef(category="still_characters", name="crimes_of_passion_asian", child_name="trystan_female_asian-neutral.png"),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png")
                ],
                dialogues=[
                    SceneDialog(character="Hero", text="The forest is getting thicker...")
                ]
            ),
            StoryboardScene(
                name="Result 1",
                description="A mysterious cabin appears between the trees",
                outgoing_scenes=["Magical Clearing"],
                verified_assets=[
                    AssetRef(category="backgrounds", name="INT_WOODEN_HOME_BEDROOM", child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg"),
                    AssetRef(category="still_characters", name="crimes_of_passion_asian", child_name="trystan_female_asian-neutral.png"),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png")
                ],
                dialogues=[
                    SceneDialog(character="Witch", text="Welcome, traveler!")
                ]
            ),
            StoryboardScene(
                name="Result 2",
                description="A beautiful clearing filled with magical elements",
                outgoing_scenes=[],  # End scene
                verified_assets=[
                    AssetRef(category="backgrounds", name="INT_WOODEN_HOME_BEDROOM", child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg"),
                    AssetRef(category="still_characters", name="crimes_of_passion_asian", child_name="trystan_female_asian-neutral.png"),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png")
                ],
                dialogues=[
                    SceneDialog(character="Fairy", text="You've found our sacred place!")
                ]
            )
        ]
    )

    config = AgentConfiguration(
        DATA_PATH="/path/to/assets",
        s3_storyboard_bucket="my-storyboard-bucket"
    )

    visualizer = Visualizer(storyboard, config)
    try:
        url = visualizer.visualize()
        print(f"Storyboard visualization uploaded successfully!")
        print(f"View it at: {url}")
    except Exception as e:
        print(f"Error generating visualization: {e}")
    finally:
        visualizer.cleanup()

if __name__ == "__main__":
    example()