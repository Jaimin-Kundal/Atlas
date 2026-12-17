"""Seed the two demo workspaces and their accounts. Safe to run repeatedly (idempotent).

    uv run python -m scripts.seed_demo

Passwords come from SEED_ADMIN_PASSWORD and SEED_MEMBER_PASSWORD (environment or .env, loaded
the same way as the app settings); nothing is hard-coded.
Member accounts are read-only and are the ones shared publicly in the demo. Admin passwords stay
private.
"""

from dataclasses import dataclass

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.security import hash_password
from backend.database.models import Organization, Role, User
from backend.database.session import get_sessionmaker

MIN_PASSWORD_LENGTH = 12


@dataclass(frozen=True)
class DemoOrg:
    slug: str
    name: str


DEMO_ORGS = (
    DemoOrg("ibm-demo", "IBM watsonx docs (simulated workspace)"),
    DemoOrg("wix-demo", "Wix help center (simulated workspace)"),
)


def demo_email(org_slug: str, role: Role) -> str:
    return f"{role.value}@{org_slug}.atlas.local"


def seed(db: Session, *, admin_password: str, member_password: str) -> list[str]:
    """Create or update the demo orgs and users. Returns a log of what changed."""
    log: list[str] = []
    passwords = {Role.ADMIN: admin_password, Role.MEMBER: member_password}
    for spec in DEMO_ORGS:
        org = db.scalars(select(Organization).where(Organization.slug == spec.slug)).one_or_none()
        if org is None:
            org = Organization(slug=spec.slug, name=spec.name)
            db.add(org)
            db.flush()  # assigns org.id
            log.append(f"created organization {spec.slug}")
        else:
            org.name = spec.name

        for role, password in passwords.items():
            email = demo_email(spec.slug, role)
            user = db.scalars(select(User).where(User.email == email)).one_or_none()
            if user is None:
                user = User(email=email, organization_id=org.id, role=role.value, password_hash="")
                db.add(user)
                log.append(f"created user {email} ({role.value})")
            else:
                log.append(f"updated user {email} ({role.value})")
            user.organization_id = org.id
            user.role = role.value
            user.password_hash = hash_password(password)
    db.commit()
    return log


class SeedSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    seed_admin_password: SecretStr = Field(min_length=MIN_PASSWORD_LENGTH)
    seed_member_password: SecretStr = Field(min_length=MIN_PASSWORD_LENGTH)


def main() -> None:
    cfg = SeedSettings()  # fails with a clear validation error if missing or too short
    with get_sessionmaker()() as db:
        log = seed(
            db,
            admin_password=cfg.seed_admin_password.get_secret_value(),
            member_password=cfg.seed_member_password.get_secret_value(),
        )
    for line in log:
        print(line)


if __name__ == "__main__":
    main()
