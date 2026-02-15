import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "bert-news-classifier"

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Prediction function
def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_class = outputs.logits.argmax(dim=1).item()
    return f"Predicted Class: {predicted_class}"

# Gradio UI
demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, placeholder="Paste news article here..."),
    outputs="text",
    title="📰 BERT News Classifier",
    description="Classify news text using a fine-tuned BERT model"
)

demo.launch(share=True)

