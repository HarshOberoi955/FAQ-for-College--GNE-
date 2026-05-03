import express from "express";
import cors from "cors";
import axios from "axios";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";

const app = express();
const PORT = 3000;
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
app.use(cors());
app.use(express.json());
app.use(express.static(__dirname));

const faqData = JSON.parse(
  fs.readFileSync(path.join(__dirname, "faq.json"), "utf-8")
);

let faqEmbeddings = [];

async function generateFaqEmbeddings() {
  console.log("🔄 Generating FAQ embeddings...");

  for (const faq of faqData) {
    const response = await axios.post(
      "http://localhost:11434/api/embeddings",
      {
        model: "nomic-embed-text",
        prompt: faq.question
      }
    );

    faqEmbeddings.push({
      question: faq.question,
      answer: faq.answer,
      embedding: response.data.embedding
    });
  }

  console.log("✅ FAQ embeddings ready");
}

await generateFaqEmbeddings();


app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "index.html"));
});


app.get("/faqs", (req, res) => {
  res.json(faqData);
});

function cosineSimilarity(a, b) {
  const dot = a.reduce((sum, val, i) => sum + val * b[i], 0);
  const normA = Math.sqrt(a.reduce((sum, val) => sum + val * val, 0));
  const normB = Math.sqrt(b.reduce((sum, val) => sum + val * val, 0));
  return dot / (normA * normB);
}

app.post("/chat", async (req, res) => {
  const userMessage = req.body.message?.trim();

  if (!userMessage) {
    return res.json({ reply: "Please enter a question." });
  }

  try {

    const userEmbeddingResponse = await axios.post(
      "http://localhost:11434/api/embeddings",
      {
        model: "nomic-embed-text",
        prompt: userMessage
      }
    );

    const userEmbedding = userEmbeddingResponse.data.embedding;


    let bestMatch = null;
    let highestScore = 0;

    faqEmbeddings.forEach(faq => {
      const score = cosineSimilarity(userEmbedding, faq.embedding);
      if (score > highestScore) {
        highestScore = score;
        bestMatch = faq;
      }
    });


    if (highestScore >= 0.65) {

      const llmResponse = await axios.post(
        "http://localhost:11434/api/generate",
        {
          model: "qwen3:8b",
          prompt: `
You are Guru Nanak Dev Engineering College assistant.
Answer ONLY using the provided context.

Context:
${bestMatch.answer}

Question:
${userMessage}

Answer:
`,
          stream: false
        }
      );

      return res.json({
        reply: llmResponse.data.response.trim()
      });
    }

    const fallbackResponse = await axios.post(
      "http://localhost:11434/api/generate",
      {
        model: "qwen3:8b",
        prompt: `
You are Guru Nanak Dev Engineering College AI assistant.
Answer clearly and professionally.

Question:
${userMessage}

Answer:
`,
        stream: false
      }
    );

    return res.json({
      reply: fallbackResponse.data.response.trim()
    });

  } catch (error) {
    console.error("❌ AI Error:", error.message);
    res.status(500).json({
      reply: "AI system error. Make sure Ollama is running."
    });
  }
});

app.listen(PORT, () => {
  console.log(`🚀 Server running at http://localhost:${PORT}`);
});