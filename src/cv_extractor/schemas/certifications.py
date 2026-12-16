"""Professional credentials and training."""

from .common import OptionalDate, OptionalText, Schema


class Certification(Schema):
    """Preserve credential details and validity dates as stated."""

    name: OptionalText = None
    issuer: OptionalText = None
    issue_date: OptionalDate = None
    expiration_date: OptionalDate = None
    credential_id: OptionalText = None
    credential_url: OptionalText = None


class Course(Schema):
    """Describe a training course and its provider."""

    name: OptionalText = None
    provider: OptionalText = None
    completion_date: OptionalDate = None
    url: OptionalText = None
