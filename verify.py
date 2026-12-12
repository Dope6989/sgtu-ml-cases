"""Offline smoke tests of the four FastAPI services with fictional profiles."""

import os
import subprocess
import sys
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parent
# Keep the original CLI identifiers independent of directory names.
CASE_DIRS = {
    "kaggle-ai-jobs": "Заменит ли ИИ человека",
    "kaggle-games": "Станет ли компьютерная игра хитом",
    "kaggle-bikes": "Прогнозирование спроса на велопрокат",
    "sgtu-dropout": "Кто вылетит из вуза",
}
MODELS = {
    "kaggle-ai-jobs": "winner_mix",
    "kaggle-bikes": "bike_rhythm",
    "sgtu-dropout": "student_blend",
    "kaggle-games": "game-fint",
}


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        for key, path in attrs:
            if key in ("src", "href") and path and path.startswith("/assets/"):
                self.paths.add(path)


def exercise(case):
    sys.path.insert(0, str(ROOT / CASE_DIRS[case]))
    from fastapi.testclient import TestClient
    from app import app

    with TestClient(app) as client:

        def get(path):
            return client.get(path).raise_for_status()

        def post(path, body):
            return client.post(path, json=body).raise_for_status().json()

        assert get("/health").json()["model"] == MODELS[case]
        pages = ["/"]
        if case == "kaggle-games":
            pages.append("/product")
        if case == "kaggle-ai-jobs":
            pages.append("/model")
        for page in pages:
            html = Assets()
            html.feed(get(page).text)
            assert html.paths
            for path in html.paths:
                assert get(path).content
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={"unexpected": 999}).status_code == 422
        if case == "kaggle-bikes":
            assert len(get("/days").json()["days"]) == 365
            forecast = get("/forecast/172").json()["hours"]
            assert len(forecast) == 24
            p = post("/predict", {"day": 172, "hour": 17})
            assert abs(forecast[17]["predicted_rentals"] - p["predicted_rentals"]) < 0.001
            assert p["predicted_rentals"] > 0
            assert all(h["predicted_rentals"] == 0 for h in get("/forecast/132").json()["hours"])
            assert client.get("/forecast/366").status_code == 422
        elif case == "sgtu-dropout":
            categories = get("/form-options").json()["categories"]
            profile = dict(
                program="Computer Science",
                age_at_enrollment=19,
                gender="Female",
                high_school_gpa=3.2,
                admission_score=78,
                international=0,
                first_generation=0,
                scholarship=1,
                sem1_gpa=3.3,
                sem1_credits_passed_pct=92,
                attendance_pct=92,
                study_hours_week=14,
                lms_logins_week=8,
                ai_tool_hours_week=1.5,
                stress_index=4,
                commute_km=8,
                part_time_job_hours=5,
                financial_aid_usd_k=5,
                tuition_debt=0,
            )
            assert profile["program"] in categories["program"]
            p = post("/predict", profile)
            assert 0 <= p["score"] <= 1 and p["dropout"] == int(p["score"] >= p["threshold"])
            assert client.post("/predict", json={**profile, "sem1_gpa": 5}).status_code == 422
        else:
            left, right = [row["values"] for row in get("/form").json()["presets"][:2]]
            p = post("/predict", left)
            pair = post("/compare", {"left": left, "right": right})
            key = "target" if case == "kaggle-games" else "probability"
            assert len(pair) == 2 and all(0 <= row[key] <= 1 for row in pair)
            assert abs(p[key] - pair[0][key]) < 1e-10
            if case == "kaggle-games":
                missing = {**left, "Просмотры трейлера (тыс.)": None}
                result = post("/compare-many", {"profiles": [left, missing, right]})
                assert len(result) == 3 and 0 <= result[1]["target"] <= 1
        print(f"{case}  {MODELS[case]}  OK", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
            raise SystemExit("Choose one of " + ", ".join(MODELS))
        exercise(sys.argv[1])
    else:
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for case in MODELS:
            subprocess.run([sys.executable, __file__, case], check=True, env=env)
