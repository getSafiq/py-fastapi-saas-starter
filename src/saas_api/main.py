"""FastAPI multi-tenant SaaS application factory, RBAC guards, and REST endpoints."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
from uuid import uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from saas_api.config import Settings
from saas_api.db import Base, build_engine, build_session_factory
from saas_api.logging_config import configure_logging
from saas_api.models import AuditLog, Project, Role, Tenant, User
from saas_api.rate_limit import RateLimitMiddleware, SlidingWindowLimiter
from saas_api.schemas import (
    AuditLogResponse,
    CreateProjectRequest,
    CreateUserRequest,
    ProjectResponse,
    RefreshRequest,
    RegisterTenantRequest,
    TokenPairResponse,
    UserResponse,
)
from saas_api.security import create_token, decode_token, hash_password, verify_password

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")


@dataclass(slots=True, frozen=True)
class AuthContext:
    user: User
    tenant_id: str
    role: Role


def _record_audit(
    db: Session, tenant_id: str, actor_id: str, action: str, resource_id: str
) -> None:
    db.add(
        AuditLog(
            tenant_id=tenant_id,
            actor_user_id=actor_id,
            action=action,
            resource_id=resource_id,
        )
    )


def create_app(settings: Settings | None = None, *, auto_create_tables: bool = True) -> FastAPI:
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    engine = build_engine(cfg.database_url)
    if auto_create_tables:
        Base.metadata.create_all(bind=engine)
    session_factory = build_session_factory(engine)

    app = FastAPI(
        title="py-fastapi-saas-starter",
        version="0.1.0",
        description="Multi-tenant SaaS API with JWT/OAuth2, RBAC, Alembic, and rate limiting.",
    )

    limiter = SlidingWindowLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )
    app.add_middleware(RateLimitMiddleware, limiter=limiter)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        req_id = request.headers.get("X-Request-ID") or uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    def get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def get_current_auth(
        token: str = Depends(oauth2_scheme),
        db: Session = Depends(get_db),
    ) -> AuthContext:
        try:
            payload = decode_token(token, cfg, expected_type="access")
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired access token",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        user = db.get(User, payload.get("sub"))
        if user is None or not user.is_active or user.tenant_id != payload.get("tid"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authenticated user is inactive or missing",
            )
        return AuthContext(user=user, tenant_id=user.tenant_id, role=Role(user.role))

    def require_roles(*allowed: Role) -> Callable[..., AuthContext]:
        allowed_set = set(allowed)

        def checker(ctx: AuthContext = Depends(get_current_auth)) -> AuthContext:
            if ctx.role not in allowed_set:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role '{ctx.role.value}' lacks permission for this action",
                )
            return ctx

        return checker

    def _issue_pair(user: User) -> TokenPairResponse:
        return TokenPairResponse(
            access_token=create_token(
                subject=user.id,
                tenant_id=user.tenant_id,
                role=user.role,
                token_type="access",
                settings=cfg,
                expires_minutes=cfg.access_token_expire_minutes,
            ),
            refresh_token=create_token(
                subject=user.id,
                tenant_id=user.tenant_id,
                role=user.role,
                token_type="refresh",
                settings=cfg,
                expires_minutes=cfg.refresh_token_expire_minutes,
            ),
        )

    @app.get("/health", tags=["system"])
    def health(db: Session = Depends(get_db)) -> dict[str, str]:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.post(
        "/api/v1/auth/register",
        response_model=TokenPairResponse,
        status_code=201,
        tags=["auth"],
    )
    def register_tenant(
        payload: RegisterTenantRequest,
        db: Session = Depends(get_db),
    ) -> TokenPairResponse:
        existing = db.scalar(select(Tenant).where(Tenant.slug == payload.tenant_slug))
        if existing is not None:
            raise HTTPException(status_code=409, detail="Tenant slug already exists")

        tenant = Tenant(name=payload.tenant_name, slug=payload.tenant_slug)
        db.add(tenant)
        db.flush()

        owner = User(
            tenant_id=tenant.id,
            email=payload.email.lower(),
            full_name=payload.full_name,
            password_hash=hash_password(payload.password),
            role=Role.OWNER.value,
        )
        db.add(owner)
        db.flush()
        _record_audit(db, tenant.id, owner.id, "tenant.registered", tenant.id)
        db.commit()
        return _issue_pair(owner)

    @app.post("/api/v1/auth/token", response_model=TokenPairResponse, tags=["auth"])
    def login_token(
        form: OAuth2PasswordRequestForm = Depends(),
        db: Session = Depends(get_db),
    ) -> TokenPairResponse:
        # Supports "tenant_slug:email" or plain "email" when unique
        raw_user = form.username.strip()
        if ":" in raw_user:
            slug, email = raw_user.split(":", 1)
            stmt = (
                select(User)
                .join(Tenant, Tenant.id == User.tenant_id)
                .where(Tenant.slug == slug.lower(), User.email == email.lower())
            )
        else:
            stmt = select(User).where(User.email == raw_user.lower())

        user = db.scalar(stmt)
        if (
            user is None
            or not user.is_active
            or not verify_password(form.password, user.password_hash)
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return _issue_pair(user)

    @app.post("/api/v1/auth/refresh", response_model=TokenPairResponse, tags=["auth"])
    def refresh_token(payload: RefreshRequest, db: Session = Depends(get_db)) -> TokenPairResponse:
        try:
            claims = decode_token(payload.refresh_token, cfg, expected_type="refresh")
        except jwt.PyJWTError as exc:
            raise HTTPException(status_code=401, detail="Invalid or expired refresh token") from exc

        user = db.get(User, claims.get("sub"))
        if user is None or not user.is_active or user.tenant_id != claims.get("tid"):
            raise HTTPException(status_code=401, detail="User unavailable")
        return _issue_pair(user)

    @app.get("/api/v1/users/me", response_model=UserResponse, tags=["users"])
    def get_me(ctx: AuthContext = Depends(get_current_auth)) -> User:
        return ctx.user

    @app.post("/api/v1/users", response_model=UserResponse, status_code=201, tags=["users"])
    def create_user(
        payload: CreateUserRequest,
        ctx: AuthContext = Depends(require_roles(Role.OWNER, Role.ADMIN)),
        db: Session = Depends(get_db),
    ) -> User:
        dup = db.scalar(
            select(User).where(User.tenant_id == ctx.tenant_id, User.email == payload.email.lower())
        )
        if dup is not None:
            raise HTTPException(status_code=409, detail="User email already exists in tenant")
        new_user = User(
            tenant_id=ctx.tenant_id,
            email=payload.email.lower(),
            full_name=payload.full_name,
            password_hash=hash_password(payload.password),
            role=payload.role.value,
        )
        db.add(new_user)
        db.flush()
        _record_audit(db, ctx.tenant_id, ctx.user.id, "user.created", new_user.id)
        db.commit()
        db.refresh(new_user)
        return new_user

    @app.get("/api/v1/users", response_model=list[UserResponse], tags=["users"])
    def list_users(
        ctx: AuthContext = Depends(get_current_auth),
        db: Session = Depends(get_db),
    ) -> list[User]:
        stmt = select(User).where(User.tenant_id == ctx.tenant_id).order_by(User.created_at.asc())
        return list(db.scalars(stmt).all())

    @app.post(
        "/api/v1/projects", response_model=ProjectResponse, status_code=201, tags=["projects"]
    )
    def create_project(
        payload: CreateProjectRequest,
        ctx: AuthContext = Depends(require_roles(Role.OWNER, Role.ADMIN, Role.MEMBER)),
        db: Session = Depends(get_db),
    ) -> Project:
        project = Project(
            tenant_id=ctx.tenant_id,
            name=payload.name,
            description=payload.description,
            created_by=ctx.user.id,
        )
        db.add(project)
        db.flush()
        _record_audit(db, ctx.tenant_id, ctx.user.id, "project.created", project.id)
        db.commit()
        db.refresh(project)
        return project

    @app.get("/api/v1/projects", response_model=list[ProjectResponse], tags=["projects"])
    def list_projects(
        ctx: AuthContext = Depends(get_current_auth),
        db: Session = Depends(get_db),
    ) -> list[Project]:
        stmt = (
            select(Project)
            .where(Project.tenant_id == ctx.tenant_id)
            .order_by(Project.created_at.desc())
        )
        return list(db.scalars(stmt).all())

    @app.delete("/api/v1/projects/{project_id}", tags=["projects"])
    def delete_project(
        project_id: str,
        ctx: AuthContext = Depends(require_roles(Role.OWNER, Role.ADMIN)),
        db: Session = Depends(get_db),
    ) -> dict[str, str]:
        project = db.scalar(
            select(Project).where(Project.id == project_id, Project.tenant_id == ctx.tenant_id)
        )
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        db.delete(project)
        _record_audit(db, ctx.tenant_id, ctx.user.id, "project.deleted", project_id)
        db.commit()
        return {"deleted": project_id}

    @app.get("/api/v1/audit-logs", response_model=list[AuditLogResponse], tags=["audit"])
    def list_audit_logs(
        action: str | None = Query(default=None, description="Filter by exact audit action"),
        actor_user_id: str | None = Query(default=None, description="Filter by actor user ID"),
        limit: int = Query(default=100, ge=1, le=500, description="Max entries to return"),
        offset: int = Query(default=0, ge=0, description="Number of entries to skip"),
        ctx: AuthContext = Depends(require_roles(Role.OWNER, Role.ADMIN)),
        db: Session = Depends(get_db),
    ) -> list[AuditLog]:
        stmt = select(AuditLog).where(AuditLog.tenant_id == ctx.tenant_id)
        if action is not None:
            stmt = stmt.where(AuditLog.action == action)
        if actor_user_id is not None:
            stmt = stmt.where(AuditLog.actor_user_id == actor_user_id)
        stmt = stmt.order_by(AuditLog.created_at.desc()).offset(offset).limit(limit)
        return list(db.scalars(stmt).all())

    return app


app = create_app()
