from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Sample text documents (our small dataset)
documents = [
    "The cat sat on the mat and looked outside.",
    "Dogs are loyal animals and great companions.",
    "Python is a popular programming language for data science.",
    "Machine learning models can learn patterns from data.",
    "The stock market experienced a sharp decline today.",
    "Investors are worried about rising inflation rates.",
    "Cats and dogs are common household pets.",
    "Deep learning is a subset of machine learning."
]
# Load a pre-trained sentence embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Convert documents into embeddings (numeric vectors)
doc_embeddings = model.encode(documents)
print("Embeddings shape:", doc_embeddings.shape)
# Get the dimension of our embeddings
dimension = doc_embeddings.shape[1]

# Create a FAISS index (using L2 distance)
index = faiss.IndexFlatL2(dimension)

# Add our document embeddings to the index
index.add(np.array(doc_embeddings))
print("Number of documents in index:", index.ntotal)
# The query we want to search for
query = "What programming language is used for data science?"

# Convert the query into an embedding
query_embedding = model.encode([query])

# Search the index for the top 3 most similar documents
k = 3
distances, indices = index.search(np.array(query_embedding), k)

# Print the results
print(f"\nQuery: {query}\n")
print("Top", k, "most similar documents:")
for rank, idx in enumerate(indices[0]):
    print(f"{rank+1}. {documents[idx]} (distance: {distances[0][rank]:.4f})")
