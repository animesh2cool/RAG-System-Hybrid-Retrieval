from openai import OpenAI

from . import config


client = OpenAI(
    api_key=config.GROQ_API_KEY,
    base_url=config.GROQ_BASE_URL,
)


def generate_hypothetical_document(query: str) -> str:
    """
    HyDE (Hypothetical Document Embeddings): ask the LLM to write a
    hypothetical answer to the query, then use that answer as the
    retrieval query instead of the raw question.

    This helps with sparse or ambiguous queries because the hypothetical
    answer contains more keywords that appear in real documents.
    """
    prompt = f"""Write a short, factual paragraph that would directly answer the following question.
Do not say "I don't know" — write a plausible, detailed answer even if you are not 100% sure.
Keep it under 150 words.

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=200,
    )

    hypothetical_doc = response.choices[0].message.content.strip()
    return hypothetical_doc


def get_hyde_query(query: str) -> str:
    """
    Returns the hypothetical document to use as the retrieval query.
    Falls back to the original query if generation fails.
    """
    try:
        hypothetical = generate_hypothetical_document(query)
        print(f"\n[HyDE] Generated hypothetical document for retrieval.")
        return hypothetical
    except Exception as e:
        print(f"[HyDE] Failed to generate hypothetical doc, using original query. Error: {e}")
        return query
