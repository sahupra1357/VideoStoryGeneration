from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from .state_manager import StateManager


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="Video Story Generation", docs_url="/")
    state = StateManager(root / "output" / ".state" / "production.sqlite3")

    @app.get("/api/projects")
    def projects() -> list[dict]:
        return state.projects()

    @app.get("/api/projects/{project_id}")
    def project(project_id: str) -> dict:
        record = state.project(project_id)
        if not record:
            raise HTTPException(404, "project not found")
        return {"project": record, "tasks": state.tasks(project_id)}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
