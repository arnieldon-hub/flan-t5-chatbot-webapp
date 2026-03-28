from flask import Flask, jsonify, render_template_string, request
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "google/flan-t5-base"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
print("Model loaded!")

app = Flask(__name__)
conversation_history = []

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Flask Chatbot</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #0f172a;
            color: #e2e8f0;
            margin: 0;
            padding: 0;
        }
        .container {
            max-width: 900px;
            margin: 40px auto;
            padding: 24px;
        }
        h1 {
            margin-bottom: 8px;
        }
        p {
            color: #94a3b8;
            margin-top: 0;
        }
        .chat-box {
            background: #111827;
            border: 1px solid #334155;
            border-radius: 12px;
            height: 500px;
            overflow-y: auto;
            padding: 16px;
            margin-bottom: 16px;
        }
        .message {
            margin: 12px 0;
            padding: 12px 14px;
            border-radius: 10px;
            max-width: 75%;
            line-height: 1.5;
            white-space: pre-wrap;
        }
        .user {
            background: #2563eb;
            color: white;
            margin-left: auto;
        }
        .bot {
            background: #1f2937;
            color: #e5e7eb;
            margin-right: auto;
        }
        form {
            display: flex;
            gap: 12px;
        }
        input[type="text"] {
            flex: 1;
            padding: 14px;
            border-radius: 10px;
            border: 1px solid #475569;
            background: #0b1220;
            color: white;
            font-size: 16px;
        }
        button {
            padding: 14px 18px;
            border: none;
            border-radius: 10px;
            background: #22c55e;
            color: #052e16;
            font-weight: bold;
            cursor: pointer;
        }
        button:hover {
            background: #16a34a;
            color: white;
        }
        .actions {
            margin-top: 12px;
        }
        .secondary {
            background: #f59e0b;
            color: #1f2937;
        }
        .secondary:hover {
            background: #d97706;
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Flask Chatbot</h1>
        <p>Open-source chatbot powered by FLAN-T5 and Flask.</p>
        <div id="chat-box" class="chat-box"></div>
        <form id="chat-form">
            <input id="message-input" type="text" placeholder="Type your message..." autocomplete="off" required>
            <button type="submit">Send</button>
        </form>
        <div class="actions">
            <button id="clear-button" class="secondary" type="button">Clear Chat</button>
        </div>
    </div>

    <script>
        const chatBox = document.getElementById("chat-box");
        const chatForm = document.getElementById("chat-form");
        const messageInput = document.getElementById("message-input");
        const clearButton = document.getElementById("clear-button");

        function addMessage(text, role) {
            const messageDiv = document.createElement("div");
            messageDiv.className = `message ${role}`;
            messageDiv.textContent = text;
            chatBox.appendChild(messageDiv);
            chatBox.scrollTop = chatBox.scrollHeight;
        }

        async function sendMessage(message) {
            const response = await fetch("/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message })
            });

            const data = await response.json();
            if (data.error) {
                addMessage(`Error: ${data.error}`, "bot");
                return;
            }
            addMessage(data.response, "bot");
        }

        chatForm.addEventListener("submit", async (event) => {
            event.preventDefault();
            const message = messageInput.value.trim();
            if (!message) {
                return;
            }

            addMessage(message, "user");
            messageInput.value = "";
            await sendMessage(message);
        });

        clearButton.addEventListener("click", async () => {
            await fetch("/clear", { method: "POST" });
            chatBox.innerHTML = "";
        });
    </script>
</body>
</html>
"""


def generate_response(user_message: str) -> str:
    history_string = "\n".join(conversation_history)
    prompt = (
        "You are a polite, professional, safe, and helpful assistant. "
        "Respond clearly and respectfully. "
        "Do not use sexual, insulting, or inappropriate language.\n\n"
        f"Conversation so far:\n{history_string}\n\n"
        f"User: {user_message}\nAssistant:"
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    conversation_history.append(f"User: {user_message}")
    conversation_history.append(f"Assistant: {response}")
    return response


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Please enter a message."}), 400

    response = generate_response(user_message)
    return jsonify({"response": response})


@app.route("/clear", methods=["POST"])
def clear_chat():
    conversation_history.clear()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(debug=True)