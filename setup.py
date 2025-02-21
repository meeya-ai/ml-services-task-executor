from setuptools import setup, find_packages

setup(
    name="ml_tasks",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        'pydantic',
        'boto3',
        'graphviz',
        'Pillow',
        'langsmith'
    ]
)