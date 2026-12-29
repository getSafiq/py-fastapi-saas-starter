"""Integration tests for multi-tenant isolation, OAuth2/JWT, RBAC, audit logs, and rate limits."""

from __future__ import annotations

from pathlib import Path

import httpx

from saas_api.config import Settings
from saas_api.main import create_app


def _make_app(tmp_path: Path, rate_limit: int = 100):  # type: ignore[no-untyped-def]
    db_url = f"sqlite:///{tmp_path / 'test_saas.db'}"
    settings = Settings(
        database_url=db_url,
        jwt_secret_key="integration-test-secret-key-32-chars!",
        rate_limit_requests=rate_limit,
        rate_limit_window_seconds=60,
    )
    return create_app(settings, auto_create_tables=True)


async def test_multi_tenant_isolation_and_rbac(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200

        # Register Tenant A (owner)
        reg_a = await client.post(
            "/api/v1/auth/register",
            json={
                "tenant_name": "Acme Corp",
                "tenant_slug": "acme",
                "email": "alice@acme.io",
                "full_name": "Alice Owner",
                "password": "Password123!",
            },
        )
        assert reg_a.status_code == 201
        tok_a = reg_a.json()["access_token"]
        refresh_a = reg_a.json()["refresh_token"]
        headers_a = {"Authorization": f"Bearer {tok_a}"}

        # Refresh token exchange
        refreshed = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_a})
        assert refreshed.status_code == 200
        assert "access_token" in refreshed.json()

        # Owner creates a project in Tenant A
        p_res = await client.post(
            "/api/v1/projects",
            headers=headers_a,
            json={"name": "Apollo", "description": "Secret roadmap"},
        )
        assert p_res.status_code == 201
        project_id = p_res.json()["id"]

        # Owner creates a VIEWER user in Tenant A
        u_res = await client.post(
            "/api/v1/users",
            headers=headers_a,
            json={
                "email": "viewer@acme.io",
                "full_name": "Victor Viewer",
                "password": "Password123!",
                "role": "viewer",
            },
        )
        assert u_res.status_code == 201

        # Viewer logs in via OAuth2 password flow (slug:email)
        login_v = await client.post(
            "/api/v1/auth/token",
            data={"username": "acme:viewer@acme.io", "password": "Password123!"},
        )
        assert login_v.status_code == 200
        headers_v = {"Authorization": f"Bearer {login_v.json()['access_token']}"}

        # Viewer can read projects, but gets 403 on creating projects or viewing audit logs
        assert len((await client.get("/api/v1/projects", headers=headers_v)).json()) == 1
        assert (
            await client.post("/api/v1/projects", headers=headers_v, json={"name": "Nope"})
        ).status_code == 403
        assert (await client.get("/api/v1/audit-logs", headers=headers_v)).status_code == 403

        # Register Tenant B and verify strict cross-tenant isolation
        reg_b = await client.post(
            "/api/v1/auth/register",
            json={
                "tenant_name": "Beta LLC",
                "tenant_slug": "beta",
                "email": "bob@beta.io",
                "full_name": "Bob Owner",
                "password": "Password123!",
            },
        )
        headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
        assert (await client.get("/api/v1/projects", headers=headers_b)).json() == []
        assert (
            await client.delete(f"/api/v1/projects/{project_id}", headers=headers_b)
        ).status_code == 404

        # Owner A can inspect audit logs and delete their own project
        logs = (await client.get("/api/v1/audit-logs", headers=headers_a)).json()
        assert any(entry["action"] == "project.created" for entry in logs)
        assert (
            await client.delete(f"/api/v1/projects/{project_id}", headers=headers_a)
        ).status_code == 200


async def test_rate_limit_middleware_enforces_429(tmp_path: Path) -> None:
    app = _make_app(tmp_path, rate_limit=2)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.get("/api/v1/users/me")
        r2 = await client.get("/api/v1/users/me")
        r3 = await client.get("/api/v1/users/me")
        assert r1.status_code == 401
        assert r2.status_code == 401
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


async def test_audit_logs_pagination_and_filtering(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "tenant_name": "Acme Corp",
                "tenant_slug": "acme-audit",
                "email": "owner@acme.io",
                "full_name": "Owner",
                "password": "Password123!",
            },
        )
        assert reg.status_code == 201
        owner_headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        admin_res = await client.post(
            "/api/v1/users",
            headers=owner_headers,
            json={
                "email": "admin@acme.io",
                "full_name": "Admin",
                "password": "Password123!",
                "role": "admin",
            },
        )
        assert admin_res.status_code == 201
        admin_id = admin_res.json()["id"]

        login_admin = await client.post(
            "/api/v1/auth/token",
            data={"username": "acme-audit:admin@acme.io", "password": "Password123!"},
        )
        assert login_admin.status_code == 200
        admin_headers = {"Authorization": f"Bearer {login_admin.json()['access_token']}"}

        # Owner creates 2 projects, admin creates 1 project (5 total audit entries)
        for name in ("P1", "P2"):
            res = await client.post("/api/v1/projects", headers=owner_headers, json={"name": name})
            assert res.status_code == 201
        res_admin = await client.post(
            "/api/v1/projects", headers=admin_headers, json={"name": "P3"}
        )
        assert res_admin.status_code == 201

        all_logs = (await client.get("/api/v1/audit-logs", headers=owner_headers)).json()
        assert len(all_logs) == 5

        # Pagination: limit and offset return disjoint slices
        page_1 = (
            await client.get("/api/v1/audit-logs?limit=2&offset=0", headers=owner_headers)
        ).json()
        page_2 = (
            await client.get("/api/v1/audit-logs?limit=2&offset=2", headers=owner_headers)
        ).json()
        assert len(page_1) == 2
        assert len(page_2) == 2
        assert {e["id"] for e in page_1}.isdisjoint({e["id"] for e in page_2})

        # Action filter
        created_logs = (
            await client.get("/api/v1/audit-logs?action=project.created", headers=owner_headers)
        ).json()
        assert len(created_logs) == 3
        assert all(entry["action"] == "project.created" for entry in created_logs)

        # Actor filter
        admin_logs = (
            await client.get(f"/api/v1/audit-logs?actor_user_id={admin_id}", headers=owner_headers)
        ).json()
        assert len(admin_logs) == 1
        assert admin_logs[0]["actor_user_id"] == admin_id
        assert admin_logs[0]["action"] == "project.created"

        # Invalid pagination bounds return 422
        assert (
            await client.get("/api/v1/audit-logs?limit=0", headers=owner_headers)
        ).status_code == 422
        assert (
            await client.get("/api/v1/audit-logs?limit=501", headers=owner_headers)
        ).status_code == 422
        assert (
            await client.get("/api/v1/audit-logs?offset=-1", headers=owner_headers)
        ).status_code == 422
