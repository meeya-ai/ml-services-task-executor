import secrets
from typing import Optional

from pydantic import BaseModel, Field

from ml_tasks.shared.models import AssetGroup, AssetQuery


class QueryResult(BaseModel):
    query: AssetQuery = Field(...)
    results: list[AssetGroup] = Field(default_factory=list)
