"""Employment history records."""

from pydantic import Field

from .common import OngoingPeriod, OptionalText, Text


class Experience(OngoingPeriod):
    """Keep one role, its employer and its responsibilities together."""

    company: OptionalText = None
    position: OptionalText = None
    employment_type: OptionalText = None
    work_mode: OptionalText = None
    location: OptionalText = None
    description: OptionalText = None
    responsibilities: list[Text] = Field(default_factory=list)
    technologies: list[Text] = Field(default_factory=list)
