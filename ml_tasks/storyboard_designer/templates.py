import os

from ml_tasks.storyboard_designer.configuration import AgentConfiguration


class TemplateManager:
    """
    A class that manages a folder of templates or "engines".
    """

    def __init__(self, config: AgentConfiguration):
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
