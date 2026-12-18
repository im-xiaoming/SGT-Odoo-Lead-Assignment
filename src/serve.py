"""Salesperson suggestion API.

Run (from the project root):  uvicorn serve:app --app-dir src --host 127.0.0.1 --port 8300
"""
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import matching
from train import MODEL_NAME


def load_model():
    """Load the production version from the registry into app.state (startup, and after each retrain)."""
    mv = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    folder = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@production"))
    app.state.bundle = joblib.load(next(folder.glob("*.joblib")))
    app.state.version, app.state.metrics = mv.version, mlflow.get_run(mv.run_id).data.metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    app.state.train = {"status": "idle"}
    yield


app = FastAPI(title="Lead assignment", lifespan=lifespan)


class LeadFeatures(BaseModel):
    country: str = ""
    industry: str = ""
    source: str = ""
    campaign: str = ""
    function: str = ""
    employees: int = 0
    tags: list[str] = []


class Lead(BaseModel):
    features: LeadFeatures
    users: list[str]  # salespeople who may take this lead (its team)


class Request(BaseModel):
    leads: list[Lead]
    open_leads: dict[str, int] = {}  # salesperson -> open leads they already have


@app.get("/health")
def health():
    s = app.state
    return {"status": "ok", "model": f"{MODEL_NAME} v{s.version}", "metrics": s.metrics}


@app.post("/match")
def match(req: Request):
    """Pick a salesperson for each lead: best expected wins without overloading anyone (see matching.py)."""
    if any(not lead.users for lead in req.leads):
        raise HTTPException(422, "every lead needs at least one candidate salesperson")
    body = req.model_dump()
    return matching.recommend(app.state.bundle, body["leads"], body["open_leads"])


def _run_training():
    t, old = app.state.train, app.state.version
    # dvc and the stage command must come from this venv, whatever PATH uvicorn was started with.
    env = {**os.environ, "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]}
    proc = subprocess.run([sys.executable, "-m", "dvc", "repro", "--force"], capture_output=True, text=True,
                          env=env, encoding="utf-8", errors="replace")
    t["log"] = (proc.stdout + proc.stderr)[-2000:]
    if proc.returncode:
        t.update(status="failed", finished=str(datetime.now()))
        return
    load_model()  # picks up the new version if train.py promoted it
    t.update(status="done", finished=str(datetime.now()), version_before=old, version_now=app.state.version)


@app.post("/train")
def train():
    """Retrain in the background with dvc repro, then reload the production version."""
    if app.state.train["status"] == "running":
        raise HTTPException(409, "training already running")
    app.state.train = {"status": "running", "started": str(datetime.now())}
    threading.Thread(target=_run_training, daemon=True).start()
    return app.state.train


@app.get("/train")
def train_status():
    """State of the last retrain: idle, running, done (with versions) or failed (with log tail)."""
    return app.state.train
