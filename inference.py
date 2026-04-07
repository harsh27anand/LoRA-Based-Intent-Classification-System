import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("./model/s1_lora_model")

# -----------------------------
# Load base model (IMPORTANT: num_labels=77)
# -----------------------------
base_model = AutoModelForSequenceClassification.from_pretrained(
    "roberta-base",
    num_labels=77
)

# -----------------------------
# Load LoRA adapter
# -----------------------------
model = PeftModel.from_pretrained(base_model, "./model/s1_lora_model")

model.to(device)
model.eval()

print("✅ Model loaded successfully!")

# -----------------------------
# Prediction function (Top-3)
# -----------------------------
def predict(text):
    text = text.lower().strip()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

        # Get top 3 predictions
        top3 = torch.topk(probs, 3)

    return top3.indices[0].tolist(), top3.values[0].tolist()


# -----------------------------
# Optional: Terminal Testing
# -----------------------------
if __name__ == "__main__":
    from labels import labels

    while True:
        text = input("\nEnter text: ")
        if text.lower() == "exit":
            break

        ids, scores = predict(text)

        print("\nTop Predictions:")
        for i, s in zip(ids, scores):
            print(f"{labels[i]} ({round(float(s)*100,2)}%)")