"""Smartphone addiction dashboard: FastAPI backend.

Run:  python app.py   then open http://127.0.0.1:8000
The models are rule_model.pkl (adults) and teen_model.pkl (teenagers), made by rule_model.py and
teen_model.py, in this folder. score.py turns them into the score.
The chatbot is in chat.py and needs an API key in .env (see .env.example).
"""
import threading
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field

import chat
import report
import rule_model
import teen_model
from score import Scorer, healthy
from smartphone_model import load

HERE = Path(__file__).resolve().parent
MODEL_PATHS = [HERE / "rule_model.pkl", HERE / "teen_model.pkl"]

# The form is built from this list. Every name is a feature column in the notebook.
# "example" is row 5 of the notebook's train.csv.
SECTIONS = [
    ("About the person", [
        dict(name="age", label="Age", unit="years", max=100, step=1, example=28),
        dict(name="gender", label="Gender", options=["Male", "Female", "Other"], example="Male"),
    ]),
    ("Screen time", [
        dict(name="daily_screen_time_hours", label="Daily screen time", unit="hours/day", max=24, step=0.01, example=7.37),
        dict(name="weekend_screen_time", label="Weekend screen time", unit="hours/day", max=24, step=0.01, example=7.85),
        dict(name="social_media_hours", label="Social media", unit="hours/day", max=24, step=0.01, example=1.78),
        dict(name="gaming_hours", label="Gaming", unit="hours/day", max=24, step=0.01, example=1.56),
        dict(name="work_study_hours", label="Work or study", unit="hours/day", max=24, step=0.01, example=3.38),
    ]),
    ("Phone habits", [
        dict(name="notifications_per_day", label="Notifications", unit="per day", max=5000, step=1, example=210),
        dict(name="app_opens_per_day", label="App opens", unit="per day", max=5000, step=1, example=40),
    ]),
    ("Wellbeing", [
        dict(name="sleep_hours", label="Sleep", unit="hours/night", max=24, step=0.01, example=8.33),
        dict(name="stress_level", label="Stress level", options=["Low", "Medium", "High"], example="High"),
        dict(name="academic_work_impact", label="Affects studies or work?", options=["No", "Yes"], example="No"),
    ]),
]
FIELDS = [f for _, fields in SECTIONS for f in fields]
TEXT_COLUMNS = [f["name"] for f in FIELDS if "options" in f]

Hours = Optional[float]


class Person(BaseModel):
    """One person's details. Anything left out is filled in the way the notebook does it."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    age: Optional[float] = Field(None, ge=0, le=100)
    gender: Optional[Literal["Male", "Female", "Other"]] = None
    daily_screen_time_hours: Hours = Field(None, ge=0, le=24)
    weekend_screen_time: Hours = Field(None, ge=0, le=24)
    social_media_hours: Hours = Field(None, ge=0, le=24)
    gaming_hours: Hours = Field(None, ge=0, le=24)
    work_study_hours: Hours = Field(None, ge=0, le=24)
    notifications_per_day: Optional[float] = Field(None, ge=0, le=5000)
    app_opens_per_day: Optional[float] = Field(None, ge=0, le=5000)
    sleep_hours: Hours = Field(None, ge=0, le=24)
    stress_level: Optional[Literal["Low", "Medium", "High"]] = None
    academic_work_impact: Optional[Literal["Yes", "No"]] = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    person: Person
    messages: list[Message] = Field(min_length=1, max_length=20)


_lock = threading.Lock()
_model = {"mtime": None, "scorer": None}


def missing_models():
    return [path.name for path in MODEL_PATHS if not path.exists()]


def get_model():
    """Load the pickles, and load them again if a file changes. None if one is not there yet."""
    if missing_models():
        return None
    with _lock:
        mtime = [path.stat().st_mtime_ns for path in MODEL_PATHS]
        if _model["mtime"] != mtime:
            adult, teen = [load(path) for path in MODEL_PATHS]
            for package, made_with in [*adult["versions"].items(), *teen["versions"].items()]:
                if package != "python" and version(package) != made_with:
                    print(f"WARNING: a model was made with {package} {made_with}, but "
                          f"{version(package)} is installed. Install {made_with} if predictions fail.")
            _model["scorer"] = Scorer(lambda people: rule_model.predict(adult, to_frame(people)),
                                      lambda people: teen_model.predict(teen, to_frame(people)))
            _model["mtime"] = mtime
        return _model["scorer"]


def to_frame(rows):
    df = pd.DataFrame(rows, columns=[f["name"] for f in FIELDS])
    for col in df.columns:
        if col in TEXT_COLUMNS:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
        else:
            df[col] = df[col].astype("float64")
    return df


app = FastAPI(title="Smartphone addiction prediction")
templates = Jinja2Templates(directory=HERE / "templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "sections": SECTIONS, "fields": FIELDS, "model_ready": not missing_models()})


def analyse(person: Person):
    answers = person.model_dump()
    given = [name for name, value in answers.items() if value is not None]
    if not given:
        raise HTTPException(422, "Fill in at least one detail first.")
    try:
        scorer = get_model()
    except Exception as error:
        raise HTTPException(500, f"The models could not be loaded: {error}")
    if scorer is None:
        raise HTTPException(503, f"{' and '.join(missing_models())} not found in the project folder.")

    if not any(name not in ("age", "gender") for name in given):
        raise HTTPException(422, "Fill in at least one phone habit, such as daily screen time.")

    # Row 0 is the person. Each other row is the same person with one answer at a healthy level,
    # which shows how far that answer moved the score.
    compare = healthy(answers)
    rows = [answers] + [{**answers, name: compare.get(name)} for name in given]
    # "probability" is the combined risk score from score.py, not the model's own output.
    scores = scorer.scores(rows)
    effects = [{"name": name, "points": round((scores[0] - s) * 100, 1)}
               for name, s in zip(given, scores[1:])]
    effects.sort(key=lambda e: -abs(e["points"]))
    return {
        "probability": round(scores[0], 4),
        "label": "Addicted" if scores[0] >= 0.5 else "Not addicted",
        "effects": effects,
        "blank": len(FIELDS) - len(given),
    }


@app.post("/predict")
def make_prediction(person: Person):
    return {**analyse(person), "chat_provider": chat.provider_name()}


@app.post("/chat")
def discuss(request: ChatRequest):
    # The result is worked out again here, so the chatbot always gets the model's real numbers.
    result = analyse(request.person)
    try:
        text = chat.reply(result, request.person.model_dump(), [m.model_dump() for m in request.messages])
    except chat.ChatError as error:
        raise HTTPException(error.status, error.message)
    return {"reply": text, "chat_provider": chat.provider_name()}


@app.post("/report")
def download_report(person: Person):
    pdf = report.build(SECTIONS, person.model_dump(), analyse(person))
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="smartphone-addiction-report.pdf"'})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
