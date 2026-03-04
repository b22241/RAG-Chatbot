import dotenv from 'dotenv';
dotenv.config();
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { Pinecone } from '@pinecone-database/pinecone';
import { pipeline } from '@xenova/transformers';

const PDF_PATH = './dsa.pdf';

// Load local embedding model (runs on your machine, no API needed)
console.log("⏳ Loading local embedding model...");
const embedder = await pipeline('feature-extraction', 'Xenova/all-mpnet-base-v2');
console.log("✅ Embedding model ready!");

async function embedTexts(texts) {
    const vectors = [];
    for (const text of texts) {
        const output = await embedder(text, { pooling: 'mean', normalize: true });
        vectors.push(Array.from(output.data));
    }
    return vectors;
}

try {
    console.log("📄 Loading PDF...");
    const pdfLoader = new PDFLoader(PDF_PATH);
    const rawDocs = await pdfLoader.load();
    console.log(`✅ Loaded ${rawDocs.length} page(s) from PDF.`);

    console.log("✂️  Splitting documents into chunks...");
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });
    const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
    console.log(`✅ Created ${chunkedDocs.length} chunks.`);

    console.log("🔢 Generating embeddings locally...");
    const texts = chunkedDocs.map(doc => doc.pageContent);
    const vectors = await embedTexts(texts);
    console.log(`✅ Generated ${vectors.length} embeddings. Dimension: ${vectors[0].length}`);

    console.log("📦 Storing vectors in Pinecone...");
    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

    // Upsert in batches of 50
    const batchSize = 50;
    for (let i = 0; i < vectors.length; i += batchSize) {
        const batch = vectors.slice(i, i + batchSize).map((values, j) => ({
            id: `doc-${i + j}`,
            values,
            metadata: {
                text: chunkedDocs[i + j].pageContent,
                source: chunkedDocs[i + j].metadata?.source || PDF_PATH,
                page: chunkedDocs[i + j].metadata?.loc?.pageNumber || 0,
            },
        }));
        await pineconeIndex.upsert(batch);
        console.log(`✅ Upserted batch ${Math.floor(i / batchSize) + 1}/${Math.ceil(vectors.length / batchSize)}`);
    }

    console.log("🎉 Indexing complete! All chunks stored in Pinecone.");

} catch (err) {
    console.error("❌ Indexing failed:", err.message);
    process.exit(1);
}