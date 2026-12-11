import os

from locust import HttpUser, between, task


endpoint_key = os.getenv("AZURE_ML_ENDPOINT_KEY")


class PredictionUser(HttpUser):
    wait_time = between(1, 2) if endpoint_key else between(0.1, 0.5)
    payload = {
        "records": [
            {
                "num_commits": 0.0,
                "num_committers": 0.0,
                "num_jobs": 0.0,
                "hours_since_prev": 0.0,
                "fail_streak": 0.0,
                "fail_rate_5": 0.0,
                "is_pr": 0.0,
                "is_master": 0.0,
                "first_build": 0.0,
                "prev_failed": 0.0,
                "is_weekend": 0.0,
                "hour_sin": 0.0,
                "hour_cos": 0.0,
                "lang_java": 0.0,
                "lang_ruby": 0.0,
            }
        ]
    }

    @task(1)
    def health(self) -> None:
        if not endpoint_key:
            self.client.get("/health")

    @task(4)
    def predict(self) -> None:
        headers = {}
        if endpoint_key:
            headers["Authorization"] = f"Bearer {endpoint_key}"
        with self.client.post(
            "/predict", json=self.payload, headers=headers, catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"prediction returned HTTP {response.status_code}")
