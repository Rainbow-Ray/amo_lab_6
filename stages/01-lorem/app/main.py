import lorem
from fastapi import FastAPI, Query

# MODEL_VERSION = "v1.0"
MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
    # raise RuntimeError("Модель сломана!")

@app.get("/infer")
def infer(type: str = Query("sentence", description="Тип текста: sentence, paragraph, text")) -> dict:
    if type == "paragraph":
        result_text = lorem.paragraph()
    elif type == "text":
        result_text = lorem.text()
    else: # По умолчанию sentence
        result_text = lorem.sentence()
        
    return {
        "model_version": MODEL_VERSION,
        "type": type,
        "result": result_text
    }


# @app.get("/infer")
# def infer() -> dict:
#     raise RuntimeError("Модель сломана!")
#     # return 
#     #  {
#     #     raise RuntimeError("Модель сломана!")
#     #     "ERROR...": "SFIJIFJIOJIFSIJSFISDOJ"
#     #     # "model_version": MODEL_VERSION,
#     #     # "result": lorem.sentence(),
#     # }

