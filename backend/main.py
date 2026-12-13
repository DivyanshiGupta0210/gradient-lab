
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="GradientLab API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "GradientLab API is running"}

@app.post("/calculate")
def calculate(data: dict):
    x = data.get("x", [])
    y = data.get("y", [])
    w = data.get("weight", 0)
    b = data.get("bias", 0)

    if not x or len(x) != len(y):
        return {"error": "Provide equally sized, non-empty x and y lists"}

    predictions = [w * value + b for value in x]
    errors = [p - actual for p, actual in zip(predictions, y)]

    loss = sum(e ** 2 for e in errors) / len(errors)
    dw = sum(2 * e * value for e, value in zip(errors, x)) / len(x)
    db = sum(2 * e for e in errors) / len(errors)

    return {
        "predictions": predictions,
        "loss": loss,
        "weight_gradient": dw,
        "bias_gradient": db
    }
