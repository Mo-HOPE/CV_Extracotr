"""Additional CV sections outside employment and formal education."""

from .common import DateRange, OptionalDate, OptionalText, Schema


class Award(Schema):
    """Describe an award or achievement and its issuer."""

    name: OptionalText = None
    issuer: OptionalText = None
    date: OptionalDate = None
    description: OptionalText = None


class Volunteering(DateRange):
    """Represent a volunteer role separately from paid employment."""

    organization: OptionalText = None
    role: OptionalText = None
    description: OptionalText = None


class Publication(Schema):
    """Describe a published work and its source."""

    title: OptionalText = None
    publisher: OptionalText = None
    date: OptionalDate = None
    url: OptionalText = None


class AdditionalSection(Schema):
    """Preserve the original heading and content of an unclassified section."""

    heading: OptionalText = None
    content: OptionalText = None
