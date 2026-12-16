"""Skills and spoken languages reported in a CV."""

from typing import Literal

from .common import OptionalText, Schema, Text


class Skill(Schema):
    """Keep a skill with its stated category and proficiency."""

    name: Text
    category: OptionalText = None
    proficiency: OptionalText = None


class Language(Schema):
    """Store the original proficiency description and optional CEFR level."""

    name: Text
    proficiency: OptionalText = None
    cefr_level: Literal["A1", "A2", "B1", "B2", "C1", "C2"] | None = None
