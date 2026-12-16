"""Personal details, address components and profile links."""

from pydantic import Field

from .common import Link, OptionalText, Schema, Text


class Address(Schema):
    """Preserve address wording alongside any available components."""

    raw: OptionalText = None
    country: OptionalText = None
    region: OptionalText = None
    city: OptionalText = None
    district: OptionalText = None
    street: OptionalText = None
    postal_code: OptionalText = None


class PersonalInfo(Schema):
    """Keep the full candidate name, professional title and multiple contact methods."""

    full_name: OptionalText = None
    professional_title: OptionalText = None
    emails: list[Text] = Field(default_factory=list)
    phones: list[Text] = Field(default_factory=list)
    address: Address | None = None


class SocialLinks(Schema):
    """Group known professional profiles and preserve additional links."""

    linkedin: OptionalText = None
    github: OptionalText = None
    portfolio: OptionalText = None
    other: list[Link] = Field(default_factory=list)
