"""Candidate information represented independently of the extraction engine."""

from pydantic import Field

from .additional import AdditionalSection, Award, Publication, Volunteering
from .certifications import Certification, Course
from .common import OptionalText, Schema, Text
from .education import Education
from .experience import Experience
from .personal_info import PersonalInfo, SocialLinks
from .projects import Project
from .skills import Language, Skill


class CVData(Schema):
    """Collect extracted CV sections with stable defaults for missing information."""

    personal_info: PersonalInfo = Field(default_factory=PersonalInfo)
    social_links: SocialLinks = Field(default_factory=SocialLinks)
    professional_summary: OptionalText = None
    experience: list[Experience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    courses: list[Course] = Field(default_factory=list)
    awards: list[Award] = Field(default_factory=list)
    volunteering: list[Volunteering] = Field(default_factory=list)
    publications: list[Publication] = Field(default_factory=list)
    interests: list[Text] = Field(default_factory=list)
    additional_sections: list[AdditionalSection] = Field(default_factory=list)
