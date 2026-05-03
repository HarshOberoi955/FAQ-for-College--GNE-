from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import json

app = Flask(__name__)


SIMILARITY_THRESHOLD = 0.40
MAX_MEMORY = 4
torch.set_num_threads(4)

print("Loading embedding model...")
embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

print("Loading Qwen model...")
model_name = "Qwen/Qwen2.5-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

llm_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)


print("Loading FAQ data...")
with open("faq.json", "r") as f:
    faqs = json.load(f)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

question_embeddings = embed_model.encode(
    questions,
    convert_to_numpy=True,
    normalize_embeddings=True
)

chat_memory = []

@app.route("/faqs")
def get_faqs():
    return jsonify(faqs)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_message = request.json.get("message", "").strip()

        if not user_message:
            return jsonify({"reply": "Please enter a question."})

        user_embedding = embed_model.encode(
            [user_message],
            convert_to_numpy=True,
            normalize_embeddings=True
)
        similarities = cosine_similarity(user_embedding, question_embeddings)

        top_indices = similarities[0].argsort()[-3:][::-1]
        top_scores = similarities[0][top_indices]

        if top_scores[-1] < SIMILARITY_THRESHOLD:
            context = "General conversation. Be polite and helpful."
        else:
            context = "\n".join([answers[i] for i in top_indices])

        chat_memory.append("User: " + user_message)
        memory_text = "\n".join(chat_memory[-MAX_MEMORY:])

        prompt = f"""
You are a strict college FAQ assistant.

Rules:
1. Answer ONLY using the provided context.
2. Do NOT add extra information.
3. Keep answer short and clear.
4. If context does not contain answer, say:
   "Sorry, this question is not available in FAQ."

Context:
{context}

Conversation:
{memory_text}

Final Answer:
"""

        inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.3,
            top_p=0.9,
            do_sample=True
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "Final Answer:" in decoded:
            reply = decoded.split("Final Answer:")[-1].strip()
        else:
            reply = decoded.strip()

        chat_memory.append("Bot: " + reply)

        return jsonify({"reply": reply})

    except Exception as e:
        print("Error:", str(e))
        return jsonify({"reply": "Server error. Please try again."})


if __name__ == "__main__":
    app.run(debug=True)