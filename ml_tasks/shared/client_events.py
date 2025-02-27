import re
from io import StringIO
from typing import List, Optional

from langgraph.types import StreamWriter
from ml_tasks.shared.logging_conf import logger
from contextlib import contextmanager
import ruamel.yaml


class EventProvider:
    def __init__(self, writer: StreamWriter, phase: str = None):
        self.writer = writer
        self.phase = phase

    def _check_phase(self):
        if not self.phase:
            raise ValueError("No phase is currently active")

    def send_event(self, event: dict):
        logger.debug(f"Sending event: {event}")
        self.writer(event)

    def send_field(self, field_name: str, field_value: str):
        self._check_phase()
        target = {"update_phase": self.phase, "field_name": field_name, "field_value": field_value,
                  "update_type": "field"}
        self.writer(target)

    def send_fields(self, fields: dict):
        for field_name, field_value in fields.items():
            self.send_field(field_name, field_value)

    def send_artifact(self, artifact_name: str, content: str, content_type: Optional[str] = None):
        self._check_phase()
        target = {
            "update_phase": self.phase,
            "update_type": "artifact",
            "artifact_name": artifact_name,
            "content": content,
            "content_type": content_type or "text/plain"
        }
        self.writer(target)

    def send_artifact_as_yaml(self, artifact_name: str, content: dict):
        yaml = ruamel.yaml.YAML()
        stream = StringIO()
        yaml.dump(content, stream) # dump yaml to stream
        self.send_artifact(artifact_name, stream.getvalue(), "application/yaml")

    def send_multi_field(self, field_name: str, field_values: List[str]):
        self._check_phase()
        for i, field_value in enumerate(field_values, start=1):
            self.send_field(f"{field_name} {i}", field_value)

    def send_field_from_xml(self, target_message: str, field_name: str, tags: List[str] | str,
                            expected: Optional[int] = None):
        self._check_phase()
        extracted = self.extract_xml_tags(target_message, tags, expected)
        if isinstance(extracted, str):
            self.send_field(field_name, extracted)
        else:
            self.send_multi_field(field_name, extracted)

    def add_reasoning(self, reasoning: str):
        self._check_phase()
        target = {"update_phase": self.phase, "reasoning": reasoning, "update_type": "reasoning"}
        self.writer(target)

    @staticmethod
    def extract_xml_tags(text: str, tags: List[str] | str, expected: Optional[int] = None) -> List[str] | str:
        if isinstance(tags, str):
            tags = [tags]

        results: List[str] = []

        for tag in tags:
            pattern = re.compile(
                r'<{tag}\b[^>]*>(.*?)</{tag}>'.format(tag=re.escape(tag)),
                re.IGNORECASE | re.DOTALL
            )
            matches = pattern.findall(text)
            results.extend(matches)

        if expected is not None:
            if len(results) != expected:
                raise ValueError(
                    f"Expected {expected} matches for tags {tags}, but found {len(results)} instead. "
                    f"Try again later."
                )
            if expected == 1:
                return results[0]

        return results

    @contextmanager
    def phase_context(self, phase_name: str):
        try:
            self.send_event({"new_phase": phase_name})
            self.phase = phase_name
            yield self
            self.send_field("status", "completed")
            self.phase = None

        except Exception as e:
            self.send_event({
                "update_phase": phase_name,
                "update_type": "field",
                "field_name": "status",
                "field_value": "failed",
                "error_message": f"{str(e)}"
            })
            raise
