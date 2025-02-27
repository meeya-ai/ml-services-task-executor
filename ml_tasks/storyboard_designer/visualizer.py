#!/usr/bin/env python3
import os
import json
import tempfile
import pathlib
import uuid
import boto3
import sys
import base64
import mimetypes

from ml_tasks.shared.models import Storyboard, StoryboardScene, AssetRef, SceneDialog
from ml_tasks.storyboard_designer.configuration import AgentConfiguration


class Visualizer:
    """
    Generates an interactive storyboard visualization using Cytoscape.js.
    - Nodes: Represent scenes with images (downloaded from S3, base64 encoded), labels, and descriptions.
    - Edges: Represent scene transitions (without labels).
    - Supports zooming, dragging, tooltips, and detailed scene information on hover.
    - Outputs a standalone HTML file.
    """

    placeholder_url = "https://placehold.co/600x400"

    def __init__(self, storyboard, config, debug_mode=True):
        self.storyboard = storyboard
        self.config = config
        self.debug_mode = debug_mode
        self.temp_dir = tempfile.mkdtemp()
        self.output_file = pathlib.Path(tempfile.NamedTemporaryFile(suffix=".html", delete=False).name)
        self.s3_client = boto3.client("s3")

    def cleanup(self):
        """Clean up temporary files."""
        if os.path.exists(self.output_file):
            os.unlink(self.output_file)
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def verify_asset_url(self, asset):
        """
        Download the asset from S3 and return a base64 encoded data URI.
        If debug mode is on or the asset is missing/not found, return a placeholder URL.
        """
        if not asset:
            return self.placeholder_url

        if asset.child_name:
            if asset.name.lower().endswith(".png") and asset.child_name.lower().endswith(".png"):
                s3_key = f"{asset.category}/{asset.name}"
            else:
                s3_key = f"{asset.category}/{asset.name}/{asset.child_name}"
        else:
            s3_key = f"{asset.category}/{asset.name}"

        # In debug mode, return placeholder instead of downloading the asset.
        if self.debug_mode:
            print(f"[DEBUG] verify_asset_url: Debug mode is on, using placeholder for asset {asset.category}/{asset.name}")
            return self.placeholder_url

        try:
            response = self.s3_client.get_object(Bucket=self.config.s3_assets_dir, Key=s3_key)
            data = response['Body'].read()
            mime_type, _ = mimetypes.guess_type(s3_key)
            if not mime_type:
                mime_type = "application/octet-stream"
            b64 = base64.b64encode(data).decode('utf-8')
            data_uri = f"data:{mime_type};base64,{b64}"
            print(f"[INFO] Asset downloaded and encoded: {s3_key}")
            return data_uri
        except Exception as e:
            print(f"[WARN] verify_asset_url: Asset {s3_key} not found. Using placeholder. Error: {e}")
            return self.placeholder_url

    def get_asset_urls(self, scene):
        """
        Get all asset data URIs for a scene.
        Returns background data URI and a list of other asset data URIs.
        """
        background_url = self.verify_asset_url(scene.background)
        asset_urls = []
        for asset in scene.assets:
            asset_urls.append(self.verify_asset_url(asset))
        return background_url, asset_urls

    def prepare_scene_data(self):
        """
        Convert the storyboard into Cytoscape scene data format.
        Each scene becomes a node with a background image, assets, dialogues, etc.
        """
        scenes_data = []

        for i, scene in enumerate(self.storyboard.scenes):
            scene_id = f"scene{i + 1}"
            background_url, asset_urls = self.get_asset_urls(scene)

            dialogue_lines = []
            for dialogue in scene.dialogues:
                character_name = dialogue.character
                if character_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    character_name = character_name.split('_')[-1].split('.')[0].capitalize()
                dialogue_lines.append(f"{character_name}: {dialogue.text}")

            outgoing_edges = []
            for target_scene_name in scene.outgoing_scenes:
                target_scene_id = None
                for j, target_scene in enumerate(self.storyboard.scenes):
                    if target_scene.name == target_scene_name:
                        target_scene_id = f"scene{j + 1}"
                        break

                if target_scene_id:
                    # No transition titles are added.
                    outgoing_edges.append({
                        "target": target_scene_id
                    })

            scene_data = {
                "id": scene_id,
                "name": scene.name,
                "description": scene.description or "No description provided",
                "narration": scene.narration or "No narration provided",
                "dialogue": dialogue_lines,
                "assets": asset_urls,
                "background": background_url,
                "outgoingEdges": outgoing_edges
            }

            scenes_data.append(scene_data)

        return scenes_data

    def generate_html(self):
        """
        Generate the full standalone HTML visualization.
        Uses Cytoscape.js for rendering the storyboard graph.
        """
        scenes_data = self.prepare_scene_data()
        scenes_data_json = json.dumps(scenes_data, indent=2)

        html = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>""" + (self.storyboard.name or "Storyboard Visualization") + """</title>
  <style>
    body, html {
      width: 100%;
      height: 100%;
      margin: 0;
      padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    #cy {
      width: 100%;
      height: 100%;
      position: absolute;
      top: 0;
      left: 0;
    }
    .controls {
      position: absolute;
      top: 10px;
      right: 10px;
      z-index: 10;
      background-color: rgba(255, 255, 255, 0.8);
      border-radius: 5px;
      padding: 5px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.3);
    }
    .controls button {
      margin: 2px;
      padding: 5px 10px;
      border: none;
      background-color: #4CAF50;
      color: white;
      border-radius: 3px;
      cursor: pointer;
      font-size: 14px;
    }
    .controls button:hover {
      background-color: #3e8e41;
    }
    .node-label {
      text-align: center;
      max-width: 400px;
      width: 100%;
    }
    .node-title {
      font-weight: bold;
      font-size: 16px;
      padding: 5px 8px;
      background-color: rgba(255, 255, 255, 0.9);
      border-radius: 4px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.2);
      margin-bottom: 5px;
      display: inline-block;
      max-width: 90%;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .node-description {
      font-size: 14px;
      padding: 3px 8px;
      background-color: rgba(255, 255, 255, 0.9);
      border-radius: 4px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.2);
      display: inline-block;
      max-width: 90%;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .tooltip {
      position: absolute;
      z-index: 1000;
      background-color: white;
      border: 1px solid #ccc;
      border-radius: 4px;
      padding: 10px;
      box-shadow: 0 2px 5px rgba(0,0,0,0.2);
      pointer-events: none;
      display: none;
      max-width: 350px;
      font-size: 14px;
    }
    .tooltip-header {
      font-weight: bold;
      margin-bottom: 8px;
      font-size: 16px;
      border-bottom: 1px solid #eee;
      padding-bottom: 5px;
    }
    .tooltip-section {
      margin-bottom: 8px;
    }
    .tooltip-section-title {
      font-weight: bold;
      margin-bottom: 3px;
    }
    .tooltip-section-content {
      padding-left: 10px;
      margin-bottom: 5px;
    }
    .tooltip-dialogue {
      font-style: italic;
      margin-bottom: 3px;
    }
  </style>
  <!-- Load Cytoscape.js -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.26.0/cytoscape.min.js"></script>
  <!-- Load the node-html-label extension -->
  <script src="https://cdn.jsdelivr.net/npm/cytoscape-node-html-label@1.2.2/dist/cytoscape-node-html-label.min.js"></script>
</head>
<body>
  <div id="cy"></div>
  <div class="controls">
    <button id="zoom-in">+</button>
    <button id="zoom-out">-</button>
    <button id="fit">Fit</button>
    <button id="reset">Reset</button>
  </div>
  <!-- Tooltip container -->
  <div id="tooltip" class="tooltip">
    <div class="tooltip-header">Scene Details</div>
    <div id="tooltip-content"></div>
  </div>
  <script>
    document.addEventListener('DOMContentLoaded', function() {
      const tooltip = document.getElementById('tooltip');
      const tooltipContent = document.getElementById('tooltip-content');
      const sceneData = """ + scenes_data_json + """;
      const nodes = sceneData.map(scene => ({
        data: scene
      }));
      const edges = [];
      sceneData.forEach(scene => {
        if (scene.outgoingEdges) {
          scene.outgoingEdges.forEach(edge => {
            // Edge data now omits any label
            edges.push({
              data: {
                id: `${scene.id}-${edge.target}`,
                source: scene.id,
                target: edge.target
              }
            });
          });
        }
      });
      const elements = nodes.concat(edges);
      // Initialize Cytoscape with a left-to-right (breadthfirst) layout
      const cy = window.cy = cytoscape({
        container: document.getElementById('cy'),
        elements: elements,
        style: [
          {
            selector: 'node',
            style: {
              'background-color': '#ffffff',
              'background-fit': 'cover',
              'background-image': 'data(background)',
              'background-position-x': '50%',
              'background-position-y': '50%',
              'border-width': 1,
              'border-color': '#3498db',
              'border-style': 'solid',
              'width': '400px',
              'height': '200px',
              'shape': 'roundrectangle',
              'label': ''
            }
          },
          {
            selector: 'node[id *= "-img-"]',
            style: {
              'label': '',
              'text-opacity': 0,
              'color': 'transparent'
            }
          },
          {
            selector: 'edge',
            style: {
              'width': 2,
              'line-color': '#3498db',
              'target-arrow-color': '#3498db',
              'target-arrow-shape': 'triangle',
              'curve-style': 'bezier',
              'font-size': '12px',
              'text-rotation': 'autorotate',
              'text-background-color': 'white',
              'text-background-opacity': 0.7,
              'text-background-padding': '2px',
              'color': '#333'
            }
          }
        ],
        layout: {
          name: 'breadthfirst',
          directed: true,
          orientation: 'horizontal',
          padding: 50
        },
        minZoom: 0.1,
        maxZoom: 3,
        wheelSensitivity: 0.3
      });
      cy.nodeHtmlLabel([
        {
          query: 'node[!parent]',
          halign: 'center',
          valign: 'top',
          halignBox: 'center',
          valignBox: 'top',
          cssClass: 'node-label',
          tpl: function(data) {
            return `<div class="node-title">${data.name}</div>`;
          }
        }
      ], {
        enablePointerEvents: true
      });
      cy.nodes().forEach(node => {
        if (node.id().startsWith('scene')) {
          createAssetGrid(node, node.data('assets'));
          addNodeTooltip(node);
        }
      });
      // Updated: Make child assets smaller and do not crop (use 'contain')
      function createAssetGrid(parentNode, assets) {
        if (!assets || assets.length === 0) return;
        const count = assets.length;
        const cols = Math.max(Math.ceil(Math.sqrt(count)), 2);
        const rows = Math.max(Math.ceil(count / cols), 2);
        const nodeWidth = 380;
        const nodeHeight = 180;
        const cellWidth = nodeWidth / cols;
        const cellHeight = nodeHeight / rows;
        // Reduce the size factor to 0.5 to make them smaller relative to the node
        const assetSize = Math.min(cellWidth, cellHeight) * 0.5;
        const startX = parentNode.position('x') - (nodeWidth / 2) + (cellWidth / 2);
        const startY = parentNode.position('y') - (nodeHeight / 2) + (cellHeight / 2);
        assets.forEach((assetUrl, index) => {
          const col = index % cols;
          const row = Math.floor(index / cols);
          const x = startX + (col * cellWidth);
          const y = startY + (row * cellHeight);
          addImageOverlay(parentNode, assetUrl, x, y, assetSize);
        });
      }
      // Updated: Use 'contain' to ensure the full image is visible (no cropping)
      function addImageOverlay(parentNode, imageUrl, x, y, size) {
        const overlayId = parentNode.id() + '-img-' + Math.floor(Math.random() * 1000000);
        cy.add({
          group: 'nodes',
          data: {
            id: overlayId,
            parent: parentNode.id(),
            name: ''
          },
          position: { x, y },
          selectable: false,
          grabbable: false,
          style: {
            'width': size,
            'height': size,
            'background-image': imageUrl,
            'background-fit': 'contain',
            'background-repeat': 'no-repeat',
            'background-opacity': 1,
            'border-width': 1,
            'border-color': '#ccc',
            'border-opacity': 0.5,
            'shape': 'rectangle',
            'z-index': 999,
            'label': '',
            'text-opacity': 0
          }
        });
      }
      function addNodeTooltip(node) {
        node.on('mouseover', function(event) {
          const data = this.data();
          let content = `
            <div class="tooltip-section">
              <div class="tooltip-section-title">Description:</div>
              <div class="tooltip-section-content">${data.description}</div>
            </div>
            <div class="tooltip-section">
              <div class="tooltip-section-title">Narration:</div>
              <div class="tooltip-section-content">${data.narration}</div>
            </div>`;
          if (data.dialogue && data.dialogue.length > 0) {
            content += `
              <div class="tooltip-section">
                <div class="tooltip-section-title">Dialogue:</div>
                <div class="tooltip-section-content">`;
            data.dialogue.forEach(line => {
              content += `<div class="tooltip-dialogue">${line}</div>`;
            });
            content += `</div></div>`;
          }
          tooltipContent.innerHTML = content;
          const renderedPos = event.renderedPosition;
          tooltip.style.left = (renderedPos.x + 10) + 'px';
          tooltip.style.top = (renderedPos.y + 10) + 'px';
          tooltip.style.display = 'block';
        });
        node.on('mouseout', function() {
          tooltip.style.display = 'none';
        });
        node.on('mousemove', function(event) {
          const renderedPos = event.renderedPosition;
          tooltip.style.left = (renderedPos.x + 10) + 'px';
          tooltip.style.top = (renderedPos.y + 10) + 'px';
        });
      }
      document.getElementById('zoom-in').addEventListener('click', () => {
        cy.zoom({
          level: cy.zoom() * 1.2,
          renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 }
        });
      });
      document.getElementById('zoom-out').addEventListener('click', () => {
        cy.zoom({
          level: cy.zoom() * 0.8,
          renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 }
        });
      });
      document.getElementById('fit').addEventListener('click', () => {
        cy.fit();
      });
      // Reset now reapplies the 'breadthfirst' layout with horizontal orientation
      document.getElementById('reset').addEventListener('click', () => {
        cy.reset();
        cy.layout({name: 'breadthfirst', directed: true, orientation: 'horizontal', padding: 50}).run();
      });
      setTimeout(() => {
        cy.fit();
      }, 100);
    });
  </script>
</body>
</html>
"""
        return html

    def upload_html(self):
        """
        Upload the HTML file to S3 and return a URL.
        """
        run_id = uuid.uuid4().hex
        s3_path = f"uploads/{run_id}.html"
        try:
            print(f"[DEBUG] Uploading HTML file to S3: {s3_path}")
            self.s3_client.upload_file(
                str(self.output_file.absolute()),
                self.config.s3_storyboard_bucket,
                s3_path,
                ExtraArgs={'ContentType': 'text/html'}
            )
            url = f"https://{self.config.s3_storyboard_bucket}.s3.amazonaws.com/{s3_path}"
            print(f"[INFO] S3 upload successful: {url}")
            return url
        except Exception as e:
            print(f"[ERROR] upload_html: Failed to upload HTML to S3: {e}")
            raise

    def visualize(self):
        """
        Generate, save, upload, and return the storyboard visualization URL.
        """
        try:
            print("[DEBUG] Generating HTML visualization...")
            html_content = self.generate_html()
            print(f"[DEBUG] Writing HTML to {self.output_file}")
            with open(self.output_file, "w", encoding="utf-8") as f:
                f.write(html_content)
            print("[DEBUG] Uploading HTML to S3...")
            url = self.upload_html()
            print(f"[DEBUG] Upload complete. URL: {url}")
            return url
        except Exception as e:
            print(f"[ERROR] visualize: {e}")
            raise
        finally:
            self.cleanup()


# Example usage:
def example():
    storyboard = Storyboard(
        name="Hidden Object Adventure",
        pitch="A mysterious adventure through hidden locations and intriguing characters.",
        scenes=[
            StoryboardScene(
                name="Bedroom Scene",
                outgoing_scenes=["Investigation Scene"],
                description="A dimly lit bedroom with hints of mystery.",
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
                    AssetRef(
                        category="items",
                        name="bondage_key.png",
                        child_name="door.png"
                    ),
                ],
                dialogues=[
                    SceneDialog(
                        character="trystan_female_asian-neutral.png",
                        text="I hear a bang on the door."
                    )
                ],
                narration="The room tells a story of secrets hidden in plain sight."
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
                    AssetRef(
                        category="items",
                        name="bondage_key.png",
                        child_name="door.png"
                    ),
                ],
                dialogues=[
                    SceneDialog(
                        character="Hero",
                        text="The forest is getting thicker..."
                    )
                ],
                narration="Our hero ventures into the unknown."
            ),
            StoryboardScene(
                name="Result 1",
                outgoing_scenes=["Result 2"],
                description="A mysterious cabin appears between the trees.",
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
                    AssetRef(
                        category="items",
                        name="bondage_key.png",
                        child_name="door.png"
                    ),
                ],
                dialogues=[
                    SceneDialog(
                        character="Witch",
                        text="Welcome, traveler!"
                    )
                ],
                narration="Mystery and magic fill the air."
            ),
            StoryboardScene(
                name="Result 2",
                outgoing_scenes=[],
                description="A beautiful clearing filled with magical elements.",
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
                    AssetRef(
                        category="items",
                        name="bondage_key.png",
                        child_name="door.png"
                    ),
                ],
                dialogues=[
                    SceneDialog(
                        character="Fairy",
                        text="You've found our sacred place!"
                    )
                ],
                narration="A clearing that shimmers with wonder."
            )
        ]
    )

    config = AgentConfiguration(
        s3_storyboard_bucket="meeya-moodboards",
        s3_assets_dir="meeya-choices-assets-clean"
    )

    visualizer = HTMLVisualizer(storyboard, config, debug_mode=False)
    try:
        url = visualizer.visualize()
        print("Storyboard visualization uploaded successfully!")
        print("View it at:", url)
    except Exception as e:
        print("Error generating visualization:", e)
        raise
    finally:
        visualizer.cleanup()


if __name__ == "__main__":
    example()
