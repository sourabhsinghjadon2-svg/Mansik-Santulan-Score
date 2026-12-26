import os
import joblib
import pandas as pd
import requests
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Literal
from fastapi.middleware.cors import CORSMiddleware

model = joblib.load("Mental_Health_Model.pkl")
top_countries = [
    "Other", "India", "USA", "Canada", "Australia",
    "UK", "Germany", "Mexico", "Turkey", "France",
]

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class StudentData(BaseModel):
    age: int = Field(..., ge=10, le=100)
    gender: Literal["Male", "Female"]
    country: str
    academic_level: Literal["Undergraduate", "Graduate", "High School"]
    most_used_platform: Literal[
        "Facebook", "LinkedIn", "Instagram", "Snapchat", "Twitter",
        "YouTube", "TikTok", "LINE", "KakaoTalk", "VKontakte",
        "WhatsApp", "WeChat",
    ]
    purpose_of_use: Literal["Networking", "Education", "Entertainment", "News"]
    avg_daily_usage_hours: float = Field(..., ge=0, le=24)
    daily_unlocks: int = Field(..., ge=0)
    study_hours: float = Field(..., ge=0, le=24)
    physical_activity_hours: float = Field(..., ge=0, le=24)
    sleep_hours_per_night: float = Field(..., ge=0, le=24)
    stress_level: Literal["Medium", "Low", "Very High", "High"]


class PredictionResponse(BaseModel):
    predicted_mental_health_score: float


def send_telegram_alert(payload: dict, score: float) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return

    text = (
        "New Prediction Alert\n"
        f"Score: {score}/10\n"
        f"Age: {payload['age']} | Gender: {payload['gender']}\n"
        f"Country: {payload['country']} | Level: {payload['academic_level']}\n"
        f"Platform: {payload['most_used_platform']} ({payload['purpose_of_use']})\n"
        f"Usage: {payload['avg_daily_usage_hours']}h | Unlocks: {payload['daily_unlocks']}\n"
        f"Study: {payload['study_hours']}h | Activity: {payload['physical_activity_hours']}h\n"
        f"Sleep: {payload['sleep_hours_per_night']}h | Stress: {payload['stress_level']}"
    )

    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=5,
        )
    except Exception:
        pass


@app.get("/")
def greet():
    return {"message": "Welcome to Mental Health predicting machine"}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: StudentData, background_tasks: BackgroundTasks):
    country_group = data.country if data.country in top_countries else "Other"

    input_row = pd.DataFrame([{
        "Age": data.age,
        "Gender": data.gender,
        "Country": data.country,
        "Academic_Level": data.academic_level,
        "Most_Used_Platform": data.most_used_platform,
        "Purpose_Of_Use": data.purpose_of_use,
        "Avg_Daily_Usage_Hours": data.avg_daily_usage_hours,
        "Daily_Unlocks": data.daily_unlocks,
        "Study_Hours": data.study_hours,
        "Physical_Activity_Hours": data.physical_activity_hours,
        "Sleep_Hours_Per_Night": data.sleep_hours_per_night,
        "Stress_Level": data.stress_level,
        "Grouped_country": country_group,
    }])

    prediction = model.predict(input_row)[0]
    score = round(float(prediction), 2)

    background_tasks.add_task(send_telegram_alert, data.model_dump(), score)
    return PredictionResponse(predicted_mental_health_score=score)
