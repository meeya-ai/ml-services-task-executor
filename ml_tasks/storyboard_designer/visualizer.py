import os
import pathlib
import tempfile
import uuid
import shutil
from typing import Dict, List, Tuple

import boto3
import graphviz
from PIL import Image, ImageDraw, ImageFont

from ml_tasks.shared.models import Storyboard, StoryboardScene, AssetRef, SceneDialog
from ml_tasks.storyboard_designer.configuration import AgentConfiguration


class Visualizer:
    def __init__(self, storyboard: Storyboard, config: AgentConfiguration):
        self.storyboard = storyboard
        self.config = config
        self.output_file: pathlib.Path = pathlib.Path(
            tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        )
        self.temp_dir = tempfile.mkdtemp()
        self.asset_cache = {}  # Cache for downloaded assets

        # Dynamically determine scene sizing based on total scene count (doubled sizes)
        scene_count = len(self.storyboard.scenes)
        # Adjust scene dimensions for better overall layout
        if scene_count <= 5:
            self.scene_width = 3600  # Doubled from 1800
            self.scene_height = 2700  # Doubled from 1350
        elif scene_count <= 10:
            self.scene_width = 3200  # Doubled from 1600
            self.scene_height = 2400  # Doubled from 1200
        elif scene_count <= 20:
            self.scene_width = 2800  # Doubled from 1400
            self.scene_height = 2100  # Doubled from 1050
        else:
            self.scene_width = 2400  # Doubled from 1200
            self.scene_height = 1800  # Doubled from 900

    def cleanup(self):
        """Clean up all temporary files and directories."""
        self.output_file.unlink(missing_ok=True)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def pull_asset(self, asset: AssetRef):
        """
        Downloads an asset from S3 and returns the local path.

        Args:
            asset: The asset reference to download

        Returns:
            str: Path to the downloaded file
        """
        # Generate a cache key for this asset
        if asset.child_name:
            cache_key = f"{asset.category}/{asset.name}/{asset.child_name}"
            s3_key = f"{asset.category}/{asset.name}/{asset.child_name}"
        else:
            cache_key = f"{asset.category}/{asset.name}"
            s3_key = f"{asset.category}/{asset.name}"

        # Check if asset is already cached
        if cache_key in self.asset_cache:
            return self.asset_cache[cache_key]

        # Create directory structure if it doesn't exist
        asset_dir = os.path.join(self.temp_dir, asset.category, asset.name)
        os.makedirs(asset_dir, exist_ok=True)

        # Determine the local path
        if asset.child_name:
            local_path = os.path.join(asset_dir, asset.child_name)
        else:
            local_path = os.path.join(asset_dir, os.path.basename(asset.name))

        # Download the file from S3
        try:
            s3_client = boto3.client("s3")
            s3_client.download_file(
                self.config.s3_assets_dir,  # New parameter for asset bucket
                s3_key,
                local_path
            )
            self.asset_cache[cache_key] = local_path
            return local_path
        except Exception as e:
            print(f"Error downloading asset {s3_key}: {e}")
            # Return a placeholder if the asset can't be downloaded
            return None

    def create_scene_composite(self, scene: StoryboardScene) -> Image.Image:
        """
        Creates a dynamically sized composite image with background and assets for a given scene.
        Assets are positioned in the middle area of the background to avoid cutoffs.

        Args:
            scene: The storyboard scene to visualize

        Returns:
            PIL.Image: Composite image with background and assets
        """
        # Use the instance's dynamic width and height
        max_width = self.scene_width
        max_height = self.scene_height

        # Get background image first
        background_image = None
        if scene.background:
            background_path = self.pull_asset(scene.background)
            if background_path and os.path.exists(background_path):
                try:
                    background_image = Image.open(background_path).convert("RGB")
                    # Create a high-res background at exact dimensions
                    new_bg = Image.new("RGB", (max_width, max_height), (240, 240, 240))
                    # Resize the background to fit the dimensions while maintaining aspect ratio
                    background_image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                    # Center the background on the new image
                    offset_x = (max_width - background_image.width) // 2
                    offset_y = (max_height - background_image.height) // 2
                    new_bg.paste(background_image, (offset_x, offset_y))
                    background_image = new_bg
                except Exception as e:
                    print(f"Error loading background image: {e}")

        # If no background or error loading, create a plain one
        if background_image is None:
            background_image = Image.new("RGB", (max_width, max_height), (240, 240, 240))

        # Get scene assets (excluding the background)
        assets = [asset for asset in scene.get_verified_assets() if asset != scene.background]

        if not assets:
            return background_image

        # Define grid for asset placement to avoid overlaps (4x4 grid, but use only the middle 2x2)
        grid_size = 4  # 4x4 grid
        # Calculate the grid cell dimensions
        cell_width = max_width // grid_size
        cell_height = max_height // grid_size

        # Define the usable area (middle 2x2 grid)
        usable_rows = [1, 2]  # Middle rows (0-indexed)
        usable_cols = [1, 2]  # Middle columns (0-indexed)

        # Create list of usable cells
        usable_cells = [(row, col) for row in usable_rows for col in usable_cols]
        used_cells = set()

        # Place each asset on the background
        composite = background_image.copy()

        for idx, asset in enumerate(assets):
            asset_path = self.pull_asset(asset)
            if not asset_path or not os.path.exists(asset_path):
                continue

            try:
                img = Image.open(asset_path).convert("RGBA")

                # Resize the asset to a reasonable size but ensure it's not too small
                # For characters, make them slightly larger
                if "character" in asset.category:
                    max_asset_width = max_width // 2.5
                    max_asset_height = max_height // 2.5
                else:
                    max_asset_width = max_width // 4
                    max_asset_height = max_height // 4

                # Dynamic scaling: for larger graphs (more scenes), make assets a bit smaller
                scene_count = len(self.storyboard.scenes)
                if scene_count > 10:
                    max_asset_width = int(max_asset_width * 0.9)
                    max_asset_height = int(max_asset_height * 0.9)

                # Ensure the asset is large enough to be visible but not too small
                min_asset_width = max_width // 8
                min_asset_height = max_height // 8

                # Resize while maintaining aspect ratio
                img.thumbnail((max(max_asset_width, min_asset_width),
                               max(max_asset_height, min_asset_height)),
                              Image.Resampling.LANCZOS)

                # Find a free cell to place the asset (only in the usable middle area)
                placed = False

                # Try to place in usable cells
                for cell_key in usable_cells:
                    if cell_key not in used_cells:
                        row, col = cell_key

                        # Calculate position (centered in the cell)
                        x = col * cell_width + (cell_width - img.width) // 2
                        y = row * cell_height + (cell_height - img.height) // 2

                        # Make sure the asset is not cut off at edges
                        x = max(x, 10)  # At least 10px from left edge
                        y = max(y, 10)  # At least 10px from top edge
                        x = min(x, max_width - img.width - 10)  # At least 10px from right edge
                        y = min(y, max_height - img.height - 10)  # At least 10px from bottom edge

                        # Paste the image with transparency
                        composite.paste(img, (x, y), img)
                        used_cells.add(cell_key)
                        placed = True
                        break

                # If all usable cells are used, find a random position in the middle area
                if not placed:
                    # Calculate a position in the middle 50% of the image
                    margin_x = max_width // 4
                    margin_y = max_height // 4
                    x = margin_x + (max_width // 2 - img.width) // 2
                    y = margin_y + (max_height // 2 - img.height) // 2

                    # Make sure the asset is fully visible
                    x = max(x, 10)
                    y = max(y, 10)
                    x = min(x, max_width - img.width - 10)
                    y = min(y, max_height - img.height - 10)

                    composite.paste(img, (x, y), img)
            except Exception as e:
                print(f"Error processing asset {asset.name}: {e}")

        return composite

    def create_scene_node(self, scene: StoryboardScene) -> Tuple[str, str]:
        """Creates a dynamically sized image for a scene node with title, composite scene, and text content."""
        # Use instance variables for dimensions
        scene_width = self.scene_width
        scene_height = self.scene_height

        # Dynamically adjust header height and font sizes based on scene dimensions
        # This ensures proportional sizing regardless of overall dimensions
        header_height = int(scene_height * 0.08)  # 8% of scene height

        # Adjust font sizes based on scene dimensions (doubled from previous values)
        title_font_size = int(scene_height * 0.04) * 2  # Doubled font size
        content_font_size = int(scene_height * 0.02) * 2  # Doubled font size

        # Adjust line height based on font size
        line_height = int(content_font_size * 1.4)

        header_bg_color = (173, 216, 230)  # Light blue

        # Generate the scene composite with background and assets
        scene_composite = self.create_scene_composite(scene)

        # Prepare text content
        text_content = []
        if scene.narration:
            text_content.append(f"Narration: {scene.narration}")
        text_content.append("\n\nDialogs:")
        for dialog in scene.dialogues:
            text_content.append(f"{dialog.character}: {dialog.text}")

        text_content.append("\n\nDescription:")
        if scene.description:
            text_content.append(scene.description)

        # Calculate text height needed with proportional font
        try:
            font = ImageFont.truetype("arial.ttf", content_font_size)
        except Exception:
            font = ImageFont.load_default()

        # Calculate text block height with proportional line height
        text_block_height = len(text_content) * line_height + int(scene_height * 0.06)  # Additional padding

        # Total image height: header + scene composite + text
        total_height = header_height + scene_composite.height + text_block_height

        # Create the complete image
        node_img = Image.new("RGB", (scene_width, total_height), "white")
        draw = ImageDraw.Draw(node_img)

        # Draw header background
        draw.rectangle([0, 0, scene_width, header_height], fill=header_bg_color)

        # Draw title with proportional font
        try:
            title_font = ImageFont.truetype("arial.ttf", title_font_size)
        except Exception:
            title_font = ImageFont.load_default()

        # Center the title
        title_text = scene.name
        try:
            text_width = draw.textlength(title_text, title_font)
        except AttributeError:  # For older PIL versions
            text_width = title_font.getsize(title_text)[0]

        text_x = (scene_width - text_width) // 2
        text_y = (header_height - title_font_size) // 2
        draw.text((text_x, text_y), title_text, fill="black", font=title_font)

        # Paste scene composite
        node_img.paste(scene_composite, (0, header_height))

        # Draw a background for text content area
        text_bg_start = header_height + scene_composite.height
        draw.rectangle(
            [0, text_bg_start, scene_width, total_height],
            fill=(245, 245, 250)  # Light background color for text area
        )

        # Draw a separator line (doubled width)
        draw.line(
            [(0, text_bg_start), (scene_width, text_bg_start)],
            fill=(150, 150, 150),
            width=4  # Doubled from 2
        )

        # Calculate text margin based on scene width
        text_margin = int(scene_width * 0.02) * 2  # Doubled margin

        # Draw text content with proportional font
        current_y = header_height + scene_composite.height + int(scene_height * 0.02)  # Add proportional padding
        for text in text_content:
            # Word wrap text to fit width
            words = text.split()
            lines = []
            current_line = []
            current_width = 0

            for word in words:
                try:
                    word_width = draw.textlength(word + " ", font)
                except AttributeError:  # For older PIL versions
                    word_width = font.getsize(word + " ")[0]

                if current_width + word_width <= scene_width - (text_margin * 2):  # Leave margin on each side
                    current_line.append(word)
                    current_width += word_width
                else:
                    lines.append(" ".join(current_line))
                    current_line = [word]
                    current_width = word_width
            if current_line:
                lines.append(" ".join(current_line))

            # Draw each wrapped line with proportional margins
            for line in lines:
                draw.text((text_margin, current_y), line, fill="black", font=font)
                current_y += line_height

            # Add extra space between different content blocks
            current_y += int(content_font_size * 0.5)

        # Add a border to the entire image with proportional width (doubled)
        border_width = max(4, int(scene_width * 0.002) * 2)  # Doubled from previous value
        draw.rectangle(
            [(0, 0), (scene_width - 1, total_height - 1)],
            outline=(100, 100, 100),
            width=border_width
        )

        # Save to temp file with high quality
        tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        node_img.save(tmp_file, format="PNG", quality=100)  # Increased quality from 95 to 100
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
        """Creates a dynamically sized visualization of the storyboard based on scene count."""
        try:
            # Get scene count and calculate appropriate dimensions
            scene_count = len(self.storyboard.scenes)

            # Dynamically adjust graph size and layout based on number of scenes (doubled sizes)
            # For small storyboards (1-5 scenes)
            if scene_count <= 5:
                size = "40,32"  # Doubled from 20,16
                nodesep = "2.0"  # Doubled from 1.0
                ranksep = "3.0"  # Doubled from 1.5
                layout = "dot"  # Hierarchical layout works well for small graphs
            # For medium storyboards (6-10 scenes)
            elif scene_count <= 10:
                size = "48,40"  # Doubled from 24,20
                nodesep = "1.8"  # Doubled from 0.9
                ranksep = "2.8"  # Doubled from 1.4
                layout = "dot"
            # For large storyboards (11-20 scenes)
            elif scene_count <= 20:
                size = "60,48"  # Doubled from 30,24
                nodesep = "1.6"  # Doubled from 0.8
                ranksep = "2.4"  # Doubled from 1.2
                layout = "fdp"  # Force-directed works better for medium-sized graphs
            # For very large storyboards (20+ scenes)
            else:
                size = "72,60"  # Doubled from 36,30
                nodesep = "1.4"  # Doubled from 0.7
                ranksep = "2.0"  # Doubled from 1.0
                layout = "sfdp"  # Scalable force-directed for large graphs

            # Create a graph with dynamic settings
            dot = graphviz.Digraph(
                comment=f"Storyboard: {self.storyboard.name}",
                engine=layout
            )

            # Set graph attributes based on scene count
            dot.attr(
                rankdir="LR",
                bgcolor="#FAFAFA",
                dpi="600",  # Doubled from 300
                size=size,
                ratio="fill",
                concentrate="true",
                margin="1.0,1.0",  # Doubled from 0.5,0.5
                nodesep=nodesep,
                ranksep=ranksep,
                overlap="false",  # Prevent node overlap
                splines="true"  # Use spline edges for better routing
            )

            # Set global edge attributes with thicker lines for high resolution
            dot.attr(
                "edge",
                color="#666666",
                penwidth="6.0",  # Doubled from 3.0
                arrowsize="3.0",  # Doubled from 1.5
                fontsize="32"  # Doubled from 16
            )

            # Create scene nodes and edges
            scene_graph = self.build_scene_graph()
            scene_map = {scene.name: scene for scene in self.storyboard.scenes}

            # Find root scenes (starting points)
            root_scenes = self.find_root_scenes(scene_graph)

            # For multiple root scenes, create an invisible root node to anchor them
            if len(root_scenes) > 1:
                dot.attr("node", shape="none", width="0", height="0")
                dot.node("root", "", style="invis")

                # Add invisible edges from root to all root scenes
                for i, root_scene in enumerate(root_scenes):
                    # Weight the edges to space the roots evenly
                    dot.edge("root", root_scene, style="invis", weight=str(5))

            # Set node attributes for scene nodes with better styling
            dot.attr(
                "node",
                shape="box",
                style="filled,rounded",
                fillcolor="white",
                fontname="Arial",
                fontsize="40",  # Doubled from 20
                margin="0.4",  # Doubled from 0.2
                penwidth="4.0"  # Doubled from 2.0
            )

            # Build node clusters based on scene relationships
            # This helps with organizing the layout for complex graphs
            if scene_count > 10:
                # Identify potential clusters (scenes that branch from the same parent)
                clusters = {}
                for scene_name, outgoing in scene_graph.items():
                    if len(outgoing) > 1:
                        clusters[scene_name] = outgoing

            # Create all scene nodes
            for scene_name, scene in scene_map.items():
                node_name, node_image = self.create_scene_node(scene)
                dot.node(
                    node_name,
                    "",
                    image=node_image,
                    imagescale="true",
                    fixedsize="false"
                )

            # Add scene transitions as edges
            for scene_name, outgoing in scene_graph.items():
                # Calculate how many outgoing connections this scene has
                # If it has many, we'll adjust edge weights to make a nice fan-out pattern
                num_outgoing = len(outgoing)

                # Add each outgoing edge
                for i, target in enumerate(outgoing):
                    # Create different edge weights to improve layout for nodes with many connections
                    if num_outgoing > 2:
                        # Adjust weight based on position in the list (center items get more weight)
                        center_distance = abs(i - (num_outgoing // 2))
                        weight = max(1, 5 - center_distance)

                        # Use different edge styles for multiple connections from same source
                        if i == 0:
                            edge_style = "solid"
                        elif i == num_outgoing - 1:
                            edge_style = "solid"
                        else:
                            edge_style = "solid"

                        dot.edge(
                            scene_name,
                            target,
                            label="",
                            weight=str(weight),
                            style=edge_style,
                            fontsize="32",  # Doubled from 16
                            fontname="Arial"
                        )
                    else:
                        # Simple edge for nodes with few connections
                        dot.edge(
                            scene_name,
                            target,
                            label="",
                            fontsize="32",  # Doubled from 16
                            fontname="Arial"
                        )

            # Save the graph to a temporary file with high quality settings
            dot.format = "png"

            # Try to use cairo renderer for best quality
            try:
                dot.render(
                    str(self.output_file.with_suffix("")),
                    format="png",
                    cleanup=True,
                    renderer="cairo",
                    formatter="cairo"
                )
            except Exception:
                # Fall back to default renderer if cairo is not available
                dot.render(str(self.output_file.with_suffix("")), format="png", cleanup=True)

            # Upload the image and return its URL
            url = self.upload_image()
            return url
        except Exception as e:
            print(f"Error generating visualization: {e}")
            # Try a fallback approach for very complex graphs
            if scene_count > 30:
                try:
                    print("Attempting fallback layout for very large graph...")
                    # For very large graphs, use simpler layout
                    dot = graphviz.Digraph(comment=f"Storyboard: {self.storyboard.name}", engine="neato")
                    dot.attr(size="80,80", overlap="scale", sep="+10")  # Doubled from 40,40 and +5
                    # Recreate the graph with simpler settings...
                    # Create all scene nodes
                    for scene_name, scene in scene_map.items():
                        node_name, node_image = self.create_scene_node(scene)
                        dot.node(
                            node_name,
                            "",
                            image=node_image,
                            imagescale="true",
                            fixedsize="false"
                        )

                    # Add scene transitions as edges
                    for scene_name, outgoing in scene_graph.items():
                        for target in outgoing:
                            dot.edge(scene_name, target, label="")

                    dot.render(str(self.output_file.with_suffix("")), format="png", cleanup=True)
                    url = self.upload_image()
                    return url
                except Exception as e2:
                    print(f"Fallback layout also failed: {e2}")
            raise
        finally:
            self.cleanup()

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

        uploaded_url = (
            f"https://{self.config.s3_storyboard_bucket}.s3.amazonaws.com/uploads/{run_id}.png"
        )
        return uploaded_url


def example():
    # Create sample storyboard data compliant with the provided models
    storyboard = Storyboard(
        name="Hidden Object Adventure",
        pitch="A mysterious adventure through hidden locations and intriguing characters.",
        scenes=[
            StoryboardScene(
                name="Bedroom Scene",
                outgoing_scenes=["Investigation Scene"],
                description="A dimly lit bedroom with hints of mystery. The room is quiet, with only subtle sounds hinting at hidden secrets.",
                background=AssetRef(
                    category="backgrounds",
                    name="INT_WOODEN_HOME_BEDROOM",
                    child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg",
                ),
                assets=[
                    AssetRef(
                        category="still_characters",
                        name="crimes_of_passion_asian",
                        child_name="trystan_female_asian-neutral.png",
                    ),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png"),
                ],
                dialogues=[
                    SceneDialog(
                        character="trystan_female_asian-neutral.png",
                        text="I hear a bang on the door.",
                    )
                ],
                narration="The room tells a story of secrets hidden in plain sight.",
            ),
            StoryboardScene(
                name="Bedroom Scene 2",
                outgoing_scenes=["Investigation Scene"],
                description="A dimly lit bedroom with hints of mystery. The room is quiet, with only subtle sounds hinting at hidden secrets.",
                background=AssetRef(
                    category="backgrounds",
                    name="INT_WOODEN_HOME_BEDROOM",
                    child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg",
                ),
                assets=[
                    AssetRef(
                        category="still_characters",
                        name="crimes_of_passion_asian",
                        child_name="trystan_female_asian-neutral.png",
                    ),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png"),
                ],
                dialogues=[
                    SceneDialog(
                        character="trystan_female_asian-neutral.png",
                        text="I hear a bang on the door.",
                    )
                ],
                narration="The room tells a story of secrets hidden in plain sight.",
            ),
            StoryboardScene(
                name="Investigation Scene",
                outgoing_scenes=["Result 1", "Result 2"],
                description="Dense vegetation surrounds our hero as he embarks on an unexpected journey.",
                background=AssetRef(
                    category="backgrounds",
                    name="INT_WOODEN_HOME_BEDROOM",
                    child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg",
                ),
                assets=[
                    AssetRef(
                        category="still_characters",
                        name="crimes_of_passion_asian",
                        child_name="trystan_female_asian-neutral.png",
                    ),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png"),
                ],
                dialogues=[SceneDialog(character="Hero", text="The forest is getting thicker...")],
            ),
            StoryboardScene(
                name="Result 1",
                outgoing_scenes=["Result 2"],
                description="A mysterious cabin appears between the trees, shrouded in mist and intrigue.",
                background=AssetRef(
                    category="backgrounds",
                    name="INT_WOODEN_HOME_BEDROOM",
                    child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg",
                ),
                assets=[
                    AssetRef(
                        category="still_characters",
                        name="crimes_of_passion_asian",
                        child_name="trystan_female_asian-neutral.png",
                    ),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png"),
                ],
                dialogues=[SceneDialog(character="Witch", text="Welcome, traveler!")],
            ),
            StoryboardScene(
                name="Result 2",
                outgoing_scenes=[],
                description="A beautiful clearing filled with magical elements and a sense of wonder.",
                background=AssetRef(
                    category="backgrounds",
                    name="INT_WOODEN_HOME_BEDROOM",
                    child_name="INT_WOODEN_HOME_BEDROOM_NIGHT.jpg",
                ),
                assets=[
                    AssetRef(
                        category="still_characters",
                        name="crimes_of_passion_asian",
                        child_name="trystan_female_asian-neutral.png",
                    ),
                    AssetRef(category="items", name="bondage_key.png", child_name="door.png"),
                ],
                dialogues=[SceneDialog(character="Fairy", text="You've found our sacred place!")],
            ),
        ],
    )

    config = AgentConfiguration(
        s3_storyboard_bucket="meeya-moodboards",
        s3_assets_dir="meeya-choices-assets-clean"
    )

    visualizer = Visualizer(storyboard, config)
    try:
        url = visualizer.visualize()
        print(f"Storyboard visualization uploaded successfully!")
        print(f"View it at: {url}")
    except Exception as e:
        print(f"Error generating visualization: {e}")
        raise
    finally:
        visualizer.cleanup()


if __name__ == "__main__":
    example()
