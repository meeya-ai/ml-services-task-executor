import pathlib
import tempfile

import boto3

from ml_tasks.shared.models import Storyboard
from ml_tasks.storyboard_designer.configuration import AgentConfiguration
from tempfile import TemporaryFile
from boto3 import s3
from langsmith.run_helpers import get_current_run_tree


class Visualizer:
    def __init__(self, storyboard: Storyboard, config: AgentConfiguration):
        self.storyboard = storyboard
        self.config = config
        self.output_file: pathlib.Path = pathlib.Path(
            tempfile.NamedTemporaryFile(
                suffix=".png", delete=False
            ).name)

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

    def visualize(self) -> str:
        url = self.upload_image()
        self.cleanup()
        return url

    def cleanup(self):
        self.output_file.unlink(missing_ok=True)
