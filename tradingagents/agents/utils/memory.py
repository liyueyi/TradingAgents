import chromadb
from chromadb.config import Settings
from openai import OpenAI


class FinancialSituationMemory:
    # Class constants for API limits
    MAX_TEXT_LENGTH = 8000  # Per-text character limit for OpenAI
    MAX_TEXT_LENGTH_ZHIPU = 2000  # Per-text character limit for ZhipuAI (stricter)
    MAX_BATCH_SIZE = 5  # Max texts per batch request (conservative limit)
    MAX_BATCH_SIZE_ZHIPU = 3  # Max texts per batch for ZhipuAI
    MAX_TOTAL_TOKENS = 8000  # Conservative token limit per batch
    MAX_BATCH_CHARS_ZHIPU = 5000  # Conservative limit for total batch size for ZhipuAI

    def __init__(self, name, config):
        import os

        self.use_zhipu = False
        self.max_batch_size = config.get("embedding_batch_size", self.MAX_BATCH_SIZE)
        self.max_text_length = config.get("embedding_max_length", self.MAX_TEXT_LENGTH)

        if config["backend_url"] == "http://localhost:11434/v1":
            self.embedding = "nomic-embed-text"
            self.client = OpenAI(base_url=config["backend_url"])
        elif config.get("llm_provider", "").lower() == "deepseek":
            # Deepseek doesn't support embeddings API, use ZhipuAI
            self.use_zhipu = True
            self.embedding = "embedding-3"
            # Override with ZhipuAI-specific limits
            self.max_batch_size = self.MAX_BATCH_SIZE_ZHIPU
            self.max_text_length = self.MAX_TEXT_LENGTH_ZHIPU
            api_key = os.getenv("ZAI_API_KEY")
            if not api_key:
                raise ValueError("ZAI_API_KEY is required for embeddings when using Deepseek LLM provider")
            try:
                from zai import ZhipuAiClient
                self.zhipu_client = ZhipuAiClient(api_key=api_key)
            except ImportError:
                raise ImportError("zai-sdk package is required. Install it with: uv pip install zai-sdk")
        else:
            self.embedding = "text-embedding-3-small"
            self.client = OpenAI(base_url=config["backend_url"])
        self.chroma_client = chromadb.Client(Settings(allow_reset=True))
        self.situation_collection = self.chroma_client.create_collection(name=name)

    def _chunk_texts_for_batch(self, texts):
        """
        Split texts into chunks that respect API limits.

        Strategy:
        1. Limit number of texts per batch (MAX_BATCH_SIZE)
        2. Limit total characters per batch (for ZhipuAI request size)
        3. Truncate individual texts to MAX_TEXT_LENGTH

        Returns:
            List of text chunks (each chunk is a list of texts)
        """
        chunks = []
        current_chunk = []
        current_chunk_chars = 0
        # Use ZhipuAI-specific limit when using ZhipuAI, otherwise use default
        MAX_BATCH_CHARS = self.MAX_BATCH_CHARS_ZHIPU if self.use_zhipu else 15000

        for text in texts:
            # Truncate individual text if needed
            truncated = False
            if len(text) > self.max_text_length:
                text = text[:self.max_text_length]
                truncated = True

            text_len = len(text)

            # Start new chunk if adding this text would exceed limits
            if (len(current_chunk) >= self.max_batch_size or
                (current_chunk_chars + text_len > MAX_BATCH_CHARS and len(current_chunk) > 0)):
                chunks.append(current_chunk)
                current_chunk = []
                current_chunk_chars = 0

            current_chunk.append(text)
            current_chunk_chars += text_len

            if truncated:
                print(f"Warning: Text truncated to {self.max_text_length} characters for embeddings")

        # Add remaining texts
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _get_zhipu_embedding_single(self, text):
        """Fallback for single text embedding (current logic)"""
        if len(text) > self.max_text_length:
            text = text[:self.max_text_length]
            print(f"Warning: Text truncated to {self.max_text_length} characters for embeddings")

        response = self.zhipu_client.embeddings.create(
            model=self.embedding,
            input=[text]
        )
        return response.data[0].embedding

    def _get_zhipu_embeddings_batch(self, texts):
        """
        Get embeddings from ZhipuAI API using batch processing.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors

        Raises:
            ValueError: If all embedding attempts fail
        """
        all_embeddings = []
        text_chunks = self._chunk_texts_for_batch(texts)

        for chunk in text_chunks:
            try:
                response = self.zhipu_client.embeddings.create(
                    model=self.embedding,
                    input=chunk  # Batch input
                )
                # Extract embeddings from response
                embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(embeddings)

            except Exception as e:
                print(f"Error in ZhipuAI embeddings batch: {e}, trying individual calls")
                # Fallback to individual calls
                for text in chunk:
                    try:
                        emb = self._get_zhipu_embedding_single(text)
                        all_embeddings.append(emb)
                    except Exception as e2:
                        print(f"Error getting single embedding: {e2}")
                        raise ValueError(f"Failed to generate embedding for text: {e2}")

        return all_embeddings

    def _get_openai_embedding_single(self, text):
        """Fallback for single text embedding with OpenAI"""
        if len(text) > self.max_text_length:
            text = text[:self.max_text_length]
            print(f"Warning: Text truncated to {self.max_text_length} characters for embeddings")

        response = self.client.embeddings.create(
            model=self.embedding,
            input=text
        )
        return response.data[0].embedding

    def _get_openai_embeddings_batch(self, texts):
        """
        Get embeddings from OpenAI API using batch processing.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors

        Raises:
            ValueError: If all embedding attempts fail
        """
        all_embeddings = []
        text_chunks = self._chunk_texts_for_batch(texts)

        for chunk in text_chunks:
            try:
                response = self.client.embeddings.create(
                    model=self.embedding,
                    input=chunk  # OpenAI supports list input
                )
                # Extract embeddings from response
                embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(embeddings)

            except Exception as e:
                print(f"Error in OpenAI embeddings batch: {e}, trying individual calls")
                # Fallback to individual calls
                for text in chunk:
                    try:
                        emb = self._get_openai_embedding_single(text)
                        all_embeddings.append(emb)
                    except Exception as e2:
                        print(f"Error getting single embedding: {e2}")
                        raise ValueError(f"Failed to generate embedding for text: {e2}")

        return all_embeddings

    def _get_embeddings_batch(self, texts):
        """
        Internal method to get embeddings for multiple texts in a single API call.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        if self.use_zhipu:
            return self._get_zhipu_embeddings_batch(texts)
        else:
            return self._get_openai_embeddings_batch(texts)

    def get_embedding(self, text):
        """
        Get embedding for a single text (maintains backward compatibility).

        Args:
            text: Text string to embed

        Returns:
            Embedding vector

        Raises:
            ValueError: If embedding generation fails
        """
        embeddings = self._get_embeddings_batch([text])
        if not embeddings:
            raise ValueError("Failed to generate embedding: empty result")
        return embeddings[0]

    def add_situations(self, situations_and_advice):
        """
        Add financial situations and their corresponding advice.

        Parameter is a list of tuples (situation, rec).
        Optimized to use batch embeddings API.
        """
        if not situations_and_advice:
            return

        situations = []
        advice = []
        ids = []

        offset = self.situation_collection.count()

        # Extract situations, advice, and ids
        for i, (situation, recommendation) in enumerate(situations_and_advice):
            situations.append(situation)
            advice.append(recommendation)
            ids.append(str(offset + i))

        # Batch get all embeddings in one API call (or multiple if chunking needed)
        embeddings = self._get_embeddings_batch(situations)

        self.situation_collection.add(
            documents=situations,
            metadatas=[{"recommendation": rec} for rec in advice],
            embeddings=embeddings,
            ids=ids,
        )

    def get_memories(self, current_situation, n_matches=1):
        """Find matching recommendations using OpenAI embeddings"""
        query_embedding = self.get_embedding(current_situation)

        results = self.situation_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_matches,
            include=["metadatas", "documents", "distances"],
        )

        matched_results = []
        for i in range(len(results["documents"][0])):
            matched_results.append(
                {
                    "matched_situation": results["documents"][0][i],
                    "recommendation": results["metadatas"][0][i]["recommendation"],
                    "similarity_score": 1 - results["distances"][0][i],
                }
            )

        return matched_results


if __name__ == "__main__":
    # Example usage
    matcher = FinancialSituationMemory()

    # Example data
    example_data = [
        (
            "High inflation rate with rising interest rates and declining consumer spending",
            "Consider defensive sectors like consumer staples and utilities. Review fixed-income portfolio duration.",
        ),
        (
            "Tech sector showing high volatility with increasing institutional selling pressure",
            "Reduce exposure to high-growth tech stocks. Look for value opportunities in established tech companies with strong cash flows.",
        ),
        (
            "Strong dollar affecting emerging markets with increasing forex volatility",
            "Hedge currency exposure in international positions. Consider reducing allocation to emerging market debt.",
        ),
        (
            "Market showing signs of sector rotation with rising yields",
            "Rebalance portfolio to maintain target allocations. Consider increasing exposure to sectors benefiting from higher rates.",
        ),
    ]

    # Add the example situations and recommendations
    matcher.add_situations(example_data)

    # Example query
    current_situation = """
    Market showing increased volatility in tech sector, with institutional investors 
    reducing positions and rising interest rates affecting growth stock valuations
    """

    try:
        recommendations = matcher.get_memories(current_situation, n_matches=2)

        for i, rec in enumerate(recommendations, 1):
            print(f"\nMatch {i}:")
            print(f"Similarity Score: {rec['similarity_score']:.2f}")
            print(f"Matched Situation: {rec['matched_situation']}")
            print(f"Recommendation: {rec['recommendation']}")

    except Exception as e:
        print(f"Error during recommendation: {str(e)}")
