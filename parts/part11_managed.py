"""Part 11: the Part 10 service, wearing the routes that managed endpoints expect.

    python -m parts.part11_managed    # from the repo root, so that `service` can be imported

SageMaker AI calls GET /ping and POST /invocations on port 8080.
Google's Agent Platform sends {"instances": [...]} and wants {"predictions": [...]},
on whatever paths you name when you upload the model.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from service.app import Batch, Trip, app, predict_batch, ready


class Instances(BaseModel):
    instances: Annotated[list[Trip], Field(min_length=1, max_length=1000)]


app.add_api_route("/ping", ready, methods=["GET"])
app.add_api_route("/invocations", predict_batch, methods=["POST"])


@app.post("/predict/instances")
def predict_instances(body: Instances) -> dict:
    return {"predictions": predict_batch(Batch(trips=body.instances)).predictions}


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    from taxi.data import save_result

    trip = {"pickup_zone": 161, "dropoff_zone": 237, "pickup_at": "2024-05-14T18:00:00"}
    with TestClient(app) as c:
        r = {
            "ping": c.get("/ping").status_code,
            "predict": c.post("/predict", json=trip).json(),
            "invocations": c.post("/invocations", json={"trips": [trip]}).json(),
            "instances": c.post("/predict/instances", json={"instances": [trip]}).json(),
        }
    save_result(11, {"managed_routes": r})
    print(r)
