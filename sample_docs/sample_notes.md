# Notes on Retrieval-Augmented Generation

Retrieval-Augmented Generation, or RAG, combines a retrieval step with a
generation step. Instead of relying purely on what a language model
memorised during training, RAG looks up relevant information from an
external knowledge base at query time and feeds it into the model's
context window before it answers. This makes answers more accurate,
up to date, and traceable back to a source document.

## Why Chunking Matters

Before any retrieval can happen, documents need to be split into smaller
pieces, or chunks, and each chunk is embedded into a vector. The quality
of these chunks has a big effect on retrieval quality. If a chunk is too
large, it mixes multiple topics and its embedding becomes a blurry
average that matches nothing well. If a chunk is too small, it loses the
surrounding context needed to make sense of it on its own.

## Smart Chunking

Smart chunking, sometimes called semantic chunking, tries to solve this
by splitting text at natural topic boundaries rather than at a fixed
character count. One common approach is to embed each sentence, measure
the similarity between consecutive sentences, and start a new chunk
whenever that similarity drops sharply, since a sharp drop usually means
the topic has shifted. This keeps each chunk internally coherent, which
tends to improve both retrieval precision and the quality of the final
generated answer.

## Embedding Backends

Different embedding models trade off cost, latency, and quality. A
TF-IDF vectorizer is free and fully offline but only captures word
overlap, not real meaning. Local neural embedding models such as
sentence-transformers capture semantic meaning much better and still run
offline once downloaded. Hosted API embeddings, such as OpenAI's
text-embedding-3-small, tend to give the best quality but cost money per
call and require a network request. Choosing the right one depends on
the constraints of the deployment: cost sensitivity, latency budget, and
whether the data is allowed to leave the local environment.

## Vector Stores

A vector store indexes embeddings so that, given a query embedding, it
can quickly return the most similar stored vectors. For small personal
scale knowledge bases, a brute-force cosine similarity search over all
stored vectors is fast enough and has the benefit of being fully
transparent and easy to debug. Production systems at larger scale
typically use approximate nearest neighbour libraries such as FAISS, or
managed vector databases, to keep search fast as the number of vectors
grows into the millions.

## Generation

The final step takes the user's question plus the retrieved chunks and
asks a language model to answer using only that context. A well-designed
prompt should instruct the model to say when the context does not
contain an answer, rather than guessing, since ungrounded guesses defeat
the purpose of retrieval in the first place.
