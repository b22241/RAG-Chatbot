import dotenv from 'dotenv';
dotenv.config();
import readlineSync from 'readline-sync';
import { Pinecone } from '@pinecone-database/pinecone';
import { pipeline } from '@xenova/transformers';
import OpenAI from 'openai';

// Groq client (OpenAI-compatible)
const groq = new OpenAI({
    apiKey: process.env.GROQ_API_KEY,
    baseURL: 'https://api.groq.com/openai/v1',
});

// Local embedding model (must match index.js)
console.log("⏳ Loading local embedding model...");
const embedder = await pipeline('feature-extraction', 'Xenova/all-mpnet-base-v2');
console.log("✅ Embedding model ready!\n");

const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

const History = [];

async function embedQuery(text) {
    const output = await embedder(text, { pooling: 'mean', normalize: true });
    return Array.from(output.data);
}

async function transformQuery(question) {
    const response = await groq.chat.completions.create({
        model: 'llama-3.3-70b-versatile',
        messages: [
            {
                role: 'system',
                content: `You are a query rewriting expert. Based on the chat history, rephrase the follow-up question into a complete standalone question. Output only the rewritten question, nothing else.`
            },
            ...History,
            { role: 'user', content: question }
        ],
    });

    return response.choices[0].message.content.trim();
}

async function chatting(userQuestion) {
    // Rewrite query if it's a follow-up
    const question = History.length > 0
        ? await transformQuery(userQuestion)
        : userQuestion;

    // Embed and search Pinecone
    const queryVector = await embedQuery(question);
    const searchResults = await pineconeIndex.query({
        topK: 10,
        vector: queryVector,
        includeMetadata: true,
    });

    const context = searchResults.matches
        .map(match => match.metadata.text)
        .join("\n\n---\n\n");

    // Add user question to history
    History.push({ role: 'user', content: userQuestion });

    // Generate answer with Groq
    const response = await groq.chat.completions.create({
        model: 'llama-3.3-70b-versatile',
        messages: [
            {
                role: 'system',
                content: `You are a Data Structures and Algorithms expert.
Answer the user's question based ONLY on the context provided below.
If the answer is not in the context, say "I could not find the answer in the provided document."
Keep answers clear, concise, and educational.

Context:
${context}`
            },
            ...History
        ],
    });

    const answer = response.choices[0].message.content;

    // Add model response to history
    History.push({ role: 'assistant', content: answer });

    console.log("\n🤖 " + answer + "\n");
}

async function main() {
    while (true) {
        const userProblem = readlineSync.question("Ask me anything --> ");
        await chatting(userProblem);
    }
}

main();