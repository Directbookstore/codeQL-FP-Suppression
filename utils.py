
import os
import numpy as np
from dotenv import load_dotenv
from typing import List
from openai import AzureOpenAI

load_dotenv()

def get_azure_client() -> AzureOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01")
    if not endpoint or not api_key:
        raise RuntimeError("Missing Azure OpenAI credentials. Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY")
    return AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)

def embed_texts(texts: List[str], deployment: str) -> np.ndarray:
    client = get_azure_client()
    embs = []
    B = 32
    for i in range(0, len(texts), B):
        chunk = texts[i:i+B]
        resp = client.embeddings.create(model=deployment, input=chunk)
        embs.extend([d.embedding for d in resp.data])
    return np.array(embs, dtype=np.float32)

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return A_norm @ B_norm.T
