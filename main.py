from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
import torch
import sys
import os

from src.tokenizer import CharTokenizer
from src.model import TransformerClassifier

app = FastAPI()
templates = Jinja2Templates(directory="templates")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COUNTRY_NAMES = ['Indian', 'Arab', 'Slav', 'Usa']

tokenizer = CharTokenizer.load('models/tokenizer.pkl')
model = TransformerClassifier(
    vocab_size=tokenizer.vocab_size,
    num_classes=4,
    embedding_dim=100
).to(DEVICE)

checkpoint = torch.load('models/model.pth', map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Model loaded on {DEVICE}")


def predict_usernames(usernames):
    results = []

    with torch.no_grad():
        for username in usernames:
            tokens = tokenizer.encode(username)
            input_ids = torch.tensor([tokens], dtype=torch.long).to(DEVICE)

            logits = model(input_ids)
            probs = torch.softmax(logits, dim=1)[0]
            predicted_class = torch.argmax(probs).item()
            confidence = probs[predicted_class].item() * 100

            results.append({
                'username': username,
                'country': COUNTRY_NAMES[predicted_class],
                'confidence': confidence,
                'all_probs': {
                    COUNTRY_NAMES[i]: probs[i].item() * 100
                    for i in range(4)
                }
            })

    return results


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict(request: Request, usernames: str = Form(...)):
    username_list = [u.strip() for u in usernames.split(',') if u.strip()]

    if not username_list:
        return templates.TemplateResponse(
            "results.html",
            {"request": request, "error": "No usernames provided"}
        )

    results = predict_usernames(username_list)

    return templates.TemplateResponse(
        "results.html",
        {"request": request, "results": results}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8888)