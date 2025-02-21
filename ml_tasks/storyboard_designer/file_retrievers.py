import os
from enum import StrEnum, auto

from jinja2 import Environment, FileSystemLoader
from singleton_decorator import singleton


class Prompt(StrEnum):
    SYSTEM_PROMPT = auto()
    DESIGN_PITCH = auto()
    DRAFT_SCENES = auto()
    GENERATE_QUERIES = auto()
    CHECK_FEASIBILITY = auto()
    CHECK_REWRITE = auto()
    FINALIZE_STORYBOARD = auto()


@singleton
class JinjaRenderer:
    def __init__(self, config):
        self.template_dir = config.prompts_dir
        self.env = Environment(loader=FileSystemLoader(self.template_dir))

    def render(self, template_name: Prompt, **kwargs):
        template_file = f"{template_name.value}.jinja"
        template = self.env.get_template(template_file)
        return template.render(**kwargs)

    def render_inline(self, template: str, **kwargs):
        template = self.env.from_string(template)
        return template.render(**kwargs)


@singleton
class TemplateManager:
    """
    A class that manages a folder of templates or "engines".
    """

    def __init__(self, config):
        self.folder_path = config.templates_dir
        self.templates = self._load_templates()

    def _load_templates(self) -> dict:
        """
        Reads all files in the folder and stores their contents in a dictionary.
        """
        templates = {}
        for filename in os.listdir(self.folder_path):
            file_path = os.path.join(self.folder_path, filename)
            if os.path.isfile(file_path):
                with open(file_path, "r", encoding="utf-8") as file:
                    templates[filename.rstrip(".md")] = file.read()
        return templates

    def get_game_styles(self) -> list:
        """
        Retrieves the names of all available game styles.
        """
        return list(self.templates.keys())

    def get_template(self, name: str) -> str:
        """
        Retrieves the content of a specific template file by name.
        """
        return self.templates.get(name)
