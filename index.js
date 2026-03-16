import fs from 'fs/promises';
import dotenv from 'dotenv';
import pdf from 'pdf-parse';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { Pinecone } from '@pinecone-database/pinecone';
import { pipeline } from '@xenova/transformers';

dotenv.config();

const PDF_PATH = './dsa.pdf';

console.log('Loading local embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-mpnet-base-v2');
console.log('Embedding model ready!');

async function embedTexts(texts) {
    const vectors = [];

    for (const text of texts) {
        const output = await embedder(text, { pooling: 'mean', normalize: true });
        vectors.push(Array.from(output.data));
    }

    return vectors;
}

async function loadPdfText(pdfPath) {
    const fileBuffer = await fs.readFile(pdfPath);
    const pdfData = await pdf(fileBuffer);

    return {
        text: pdfData.text,
        pageCount: pdfData.numpages ?? 1,
    };
}

try {
    console.log('Loading PDF...');
    const rawPdf = await loadPdfText(PDF_PATH);
    console.log(`Loaded ${rawPdf.pageCount} page(s) from PDF.`);

    console.log('Splitting document into chunks...');
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });

    const chunks = await textSplitter.splitText(rawPdf.text);
    const chunkedDocs = chunks.map((chunk, index) => ({
        pageContent: chunk,
        metadata: {
            source: PDF_PATH,
            chunk: index,
        },
    }));
    console.log(`Created ${chunkedDocs.length} chunks.`);

    console.log('Generating embeddings locally...');
    const texts = chunkedDocs.map((doc) => doc.pageContent);
    const vectors = await embedTexts(texts);
    console.log(`Generated ${vectors.length} embeddings. Dimension: ${vectors[0].length}`);

    console.log('Storing vectors in Pinecone...');
    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

    const batchSize = 50;
    for (let i = 0; i < vectors.length; i += batchSize) {
        const batch = vectors.slice(i, i + batchSize).map((values, j) => ({
            id: `doc-${i + j}`,
            values,
            metadata: {
                text: chunkedDocs[i + j].pageContent,
                source: chunkedDocs[i + j].metadata.source,
                chunk: chunkedDocs[i + j].metadata.chunk,
            },
        }));

        await pineconeIndex.upsert(batch);
        console.log(`Upserted batch ${Math.floor(i / batchSize) + 1}/${Math.ceil(vectors.length / batchSize)}`);
    }

    console.log('Indexing complete! All chunks stored in Pinecone.');
} catch (err) {
    console.error('Indexing failed:', err.message);
    process.exit(1);
}
