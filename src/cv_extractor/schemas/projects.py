"""Project history and associated references."""

from pydantic import Field

from .common import DateRange, Link, OptionalText, Text


class Project(DateRange):
    """Group one project's role, highlights, technology stack and links."""

    name: OptionalText = None
    description: OptionalText = None
    role: OptionalText = None
    technologies: list[Text] = Field(default_factory=list)
    highlights: list[Text] = Field(default_factory=list)
    links: list[Link] = Field(default_factory=list)
