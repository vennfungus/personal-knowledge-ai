from fastapi import FastAPI

app = FastAPI(title="Personal Knowledge AI")


@app.get("/")
def root():
    return {"status": "ok"}
