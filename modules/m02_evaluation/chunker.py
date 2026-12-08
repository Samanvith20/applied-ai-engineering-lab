
def chunk_documents(documents):
    chunks = []

    for document in documents:
        paragraphs = [
            paragraph.strip()
            for paragraph in document["content"].split("\n\n")
            if paragraph.strip()
        ]

        # Combine the document heading with its content.
        content = "\n\n".join(paragraphs)

        chunks.append({
            "chunk_id": f"{document['document_id']}_chunk_1",
            "document_id": document["document_id"],
            "source": document["source"],
            "content": content
        })

    return chunks
