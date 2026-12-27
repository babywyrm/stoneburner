"""FastAPI app factory for the atomics API server."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, Request, Response

from atomics import __version__
from atomics.api.auth import ApiKeyAuth, NoAuth
from atomics.api.callers import CallerRateLimiter
from atomics.api.config import ServerSettings
from atomics.api.dashboard import router as dashboard_router
from atomics.api.headers import (
    RequestBodyLimitMiddleware,
    loopback_host_middleware,
    security_headers_middleware,
)
from atomics.api.jobs import JobManager
from atomics.api.request_log import request_log_middleware
from atomics.api.routes import router
from atomics.distributed import routes as distributed_routes
from atomics.distributed.auth import WorkerAuth
from atomics.distributed.coordinator import Coordinator
from atomics.storage.schema import init_db
from atomics.validation import deny_private_egress_context

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: ServerSettings = app.state.settings
    coordinator = Coordinator(
        init_db(settings.db_path),
        worker_absent_after_seconds=settings.worker_absent_after_seconds,
        max_workers=settings.max_registered_workers,
    )
    app.state.coordinator = coordinator
    app.state.job_manager = JobManager(
        max_active=settings.max_active_jobs,
        max_retained=settings.max_retained_jobs,
        max_active_per_caller=settings.max_active_jobs_per_caller,
        max_spend_usd_per_caller=settings.max_spend_usd_per_caller,
        max_job_seconds_per_caller=settings.max_job_seconds_per_caller,
        db_path=settings.db_path,
        extra_active_counts=lambda owner: (
            coordinator.active_job_count(),
            coordinator.active_job_count_for(owner),
        ),
        deny_private_egress=settings.deny_private_egress,
    )
    app.state.rate_limiter = CallerRateLimiter(settings.max_requests_per_minute_per_caller)
    if settings.no_auth:
        logger.warning(
            "Running with --no-auth: every request is the same anonymous caller, "
            "so per-caller job quotas cannot partition capacity."
        )
    if settings.no_auth:
        app.state.worker_auth = NoAuth()
    else:
        if not settings.worker_api_keys and settings.api_keys:
            logger.warning(
                "No --worker-api-key set: workers share the submitter keys, so a "
                "worker credential also authorizes run and eval submission."
            )
        app.state.worker_auth = WorkerAuth(set(settings.effective_worker_keys))
    yield
    # Shutdown: cancel any running jobs gracefully
    manager: JobManager = app.state.job_manager
    for job in manager.jobs.values():
        if job._task and not job._task.done():
            job._task.cancel()
            try:
                await job._task
            except asyncio.CancelledError:
                pass
    manager.close()
    app.state.coordinator._conn.close()


def create_app(
    settings: ServerSettings | None = None,
    *,
    no_auth: bool | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    settings = settings or ServerSettings()
    if no_auth is not None:
        settings = replace(settings, no_auth=no_auth)
    if db_path is not None:
        settings = replace(settings, db_path=db_path)
    # The docs pages skip auth and map every route; only a loopback --no-auth
    # server, which already trusts its caller, serves them.
    docs = settings.no_auth
    app = FastAPI(
        title="atomics API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.settings = settings
    app.state.auth = NoAuth() if settings.no_auth else ApiKeyAuth(settings.api_keys)
    app.state.rate_limiter = CallerRateLimiter(settings.max_requests_per_minute_per_caller)
    # Registration order is inverted at runtime: the last registered runs
    # outermost. Request logging goes last so it wraps everything, timing the
    # full request and tagging even responses that other middleware produced.
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=settings.max_request_body_bytes)
    if settings.no_auth:
        app.middleware("http")(loopback_host_middleware)
    if settings.deny_private_egress:

        @app.middleware("http")
        async def _deny_private_egress_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            with deny_private_egress_context(True):
                return await call_next(request)

    app.middleware("http")(security_headers_middleware)
    app.middleware("http")(request_log_middleware)
    app.include_router(router)
    app.include_router(distributed_routes.router)
    if settings.with_dashboard:
        app.include_router(dashboard_router)
    return app
