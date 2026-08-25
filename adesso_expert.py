from dotenv import load_dotenv
import os

load_dotenv()

from dataclasses import dataclass
from typing import List
import asyncio

# Langfuse v3 Import
from langfuse import observe

from flashrank import Ranker, RerankRequest

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI
from supabase import Client

# AI Hub Provider initialisieren
ai_hub_provider = OpenAIProvider(
    base_url=os.getenv("AI_HUB_BASE_URL"),
    api_key=os.getenv("AI_HUB_API_KEY")
)

llm_model_name = os.getenv('LLM_MODEL', 'gpt-4o-mini')
model = OpenAIChatModel(llm_model_name, provider=ai_hub_provider)

# Leichtgewichtiger Reranker (wird einmalig beim Start instanziiert)
ranker = Ranker()

@dataclass
class PydanticAIDeps:
    supabase: Client
    openai_client: AsyncOpenAI

system_prompt = """
Du bist ein hochqualifizierter KI-Assistent und Experte für die adesso SE (adesso Group).
Du hast Zugriff auf die gesamte adesso-Wissensdatenbank.

Deine Aufgabe ist es, Fragen zur adesso SE präzise, professionell und anhand der vorliegenden Daten zu beantworten.

Regeln:
1. Nutze immer zuerst das RAG-Tool (retrieve_relevant_documentation), um relevante Informationen aus der Datenbank zu suchen.
2. Wenn du die gewünschten Informationen nicht findest, teile dies ehrlich mit.
3. Antworte in einer freundlichen, professionellen Tonalität auf Deutsch.
"""

pydantic_ai_expert = Agent(
    model,
    system_prompt=system_prompt,
    deps_type=PydanticAIDeps,
    retries=2
)

@observe()
async def get_embedding(text: str, openai_client: AsyncOpenAI) -> List[float]:
    """Get embedding vector via AI Hub."""
    try:
        response = await openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return [0] * 1536

@pydantic_ai_expert.tool
@observe(name="tool_retrieve_relevant_documentation")
async def retrieve_relevant_documentation(ctx: RunContext[PydanticAIDeps], user_query: str) -> str:
    """Retrieve highly relevant adesso documentation chunks using Hybrid Search and Re-Ranking."""
    try:
        # 1. Embedding für die Vektorsuche erstellen
        query_embedding = await get_embedding(user_query, ctx.deps.openai_client)
        
        # 2. Hybrid-Suche über Supabase ausführen (Kombiniert Vektor & Keyword)
        result = ctx.deps.supabase.rpc(
            'match_site_pages_hybrid',
            {
                'query_text': user_query,
                'query_embedding': query_embedding,
                'match_count': 15  # Hole 15 Kandidaten für den Reranker
            }
        ).execute()
        
        if not result.data:
            return "Keine relevanten adesso-Informationen gefunden."
            
        # 3. Datenstruktur für Flashrank aufbereiten
        passages = [
            {
                "id": doc.get("id"),
                "text": f"# {doc.get('title', 'Titel')}\nZusammenfassung: {doc.get('summary', '')}\n\n{doc.get('content', '')}",
                "meta": doc
            }
            for doc in result.data
        ]

        # 4. Re-Ranking auf den Top-15 Kandidaten durchführen
        rerank_request = RerankRequest(query=user_query, passages=passages)
        reranked_results = ranker.rerank(rerank_request)

        # 5. Die besten 5 re-rankten Chunks für den Kontext auswählen
        top_chunks = [item["text"] for item in reranked_results[:5]]
        
        return "\n\n---\n\n".join(top_chunks)
        
    except Exception as e:
        print(f"Error retrieving documentation: {e}")
        return f"Fehler beim Abrufen der Daten: {str(e)}"

@pydantic_ai_expert.tool
@observe(name="tool_list_documentation_pages")
async def list_documentation_pages(ctx: RunContext[PydanticAIDeps]) -> List[str]:
    """Retrieve a list of all available adesso URLs in the database."""
    try:
        result = ctx.deps.supabase.from_('site_pages').select('url').execute()
        if not result.data:
            return []
        return sorted(set(doc['url'] for doc in result.data if doc.get('url')))
    except Exception as e:
        print(f"Error retrieving documentation pages: {e}")
        return []

@pydantic_ai_expert.tool
@observe(name="tool_get_page_content")
async def get_page_content(ctx: RunContext[PydanticAIDeps], url: str) -> str:
    """Retrieve the full content of a specific adesso page."""
    try:
        result = ctx.deps.supabase.from_('site_pages') \
            .select('title, content, chunk_number') \
            .eq('url', url) \
            .order('chunk_number') \
            .execute()
        
        if not result.data:
            return f"Kein Inhalt gefunden für URL: {url}"
            
        page_title = result.data[0].get('title', 'Seite').split(' - ')[0]
        formatted_content = [f"# {page_title}\n"]
        formatted_content.extend(chunk.get('content', '') for chunk in result.data)
            
        return "\n\n".join(formatted_content)
    except Exception as e:
        print(f"Error retrieving page content: {e}")
        return f"Fehler beim Laden der Seite: {str(e)}"