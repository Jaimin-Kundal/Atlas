"""scripts/seed_demo.py creates the two demo workspaces and is idempotent."""

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import Organization, Role, User
from scripts.seed_demo import demo_email, seed

ADMIN_PW = "admin-password-for-tests"
MEMBER_PW = "member-password-for-tests"


def test_seed_is_idempotent_and_accounts_work(db: Session, client: TestClient) -> None:
    seed(db, admin_password=ADMIN_PW, member_password=MEMBER_PW)
    seed(db, admin_password=ADMIN_PW, member_password=MEMBER_PW)  # second run: no duplicates

    slugs = set(db.scalars(select(Organization.slug)))
    assert {"ibm-demo", "wix-demo"} <= slugs
    demo_users = db.scalar(
        select(func.count()).select_from(User).where(User.email.like("%.atlas.local"))
    )
    assert demo_users == 4

    for slug in ("ibm-demo", "wix-demo"):
        for role, password in ((Role.ADMIN, ADMIN_PW), (Role.MEMBER, MEMBER_PW)):
            resp = client.post(
                "/auth/login", json={"email": demo_email(slug, role), "password": password}
            )
            assert resp.status_code == 200, (slug, role)
            user = resp.json()["user"]
            assert user["role"] == role.value
            assert user["organization"]["slug"] == slug
