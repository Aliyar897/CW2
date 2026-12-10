from locust import HttpUser, between, task


class PredictionUser(HttpUser):
    wait_time = between(0.1, 0.5)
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
        self.client.get("/health")

    @task(4)
    def predict(self) -> None:
        with self.client.post(
            "/predict", json=self.payload, catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"prediction returned HTTP {response.status_code}")
