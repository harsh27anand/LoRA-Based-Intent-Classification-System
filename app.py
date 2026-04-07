import gradio as gr
from inference import predict
from labels import labels

def classify(text):
    ids, scores = predict(text)

    # Format output nicely
    output = ""
    
    for idx, (i, s) in enumerate(zip(ids, scores)):
        percent = round(float(s) * 100, 2)

        if idx == 0:
            output += f"🔥 Top Prediction:\n➡ {labels[i]} ({percent}%)\n\n"
        else:
            output += f"• {labels[i]} ({percent}%)\n"

    return output


# -----------------------------
# Custom UI Styling
# -----------------------------
with gr.Blocks(title="LoRA Intent Classifier") as demo:

    gr.Markdown("""
    # 💳 LoRA-Based Intent Classification System
    ### Efficient Transformer Fine-Tuning for Banking Queries

    Enter a banking query below to predict user intent.
    """)

    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                lines=3,
                placeholder="Type something like: I forgot my passcode...",
                label="User Input"
            )

            submit_btn = gr.Button("Predict Intent 🚀")

        with gr.Column():
            output_text = gr.Textbox(
                label="Prediction Output",
                lines=8
            )

    # Button click
    submit_btn.click(
        fn=classify,
        inputs=input_text,
        outputs=output_text
    )

    gr.Markdown("""
    ---
    ⚡ Built using LoRA + RoBERTa | Efficient AI with minimal parameters 
    """)

# Launch
demo.launch(debug=True)