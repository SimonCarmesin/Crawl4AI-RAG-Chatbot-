import os
import re
import sys
import json
import asyncio
import requests
from xml.etree import ElementTree
from typing import List, Dict, Any
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse
from dotenv import load_dotenv

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from openai import AsyncOpenAI
from supabase import create_client, Client

load_dotenv()

openai_client = AsyncOpenAI(
    api_key=os.getenv("AI_HUB_API_KEY"),
    base_url=os.getenv("AI_HUB_BASE_URL")
)

supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

# Semaphore zur Begrenzung zeitgleicher OpenAI-Requests (verhindert 429 Errors)
openai_semaphore = asyncio.Semaphore(10)

@dataclass
class ProcessedChunk:
    url: str
    chunk_number: int
    title: str
    summary: str
    content: str
    metadata: Dict[str, Any]
    embedding: List[float]

def chunk_text(text: str, chunk_size: int = 1500, overlap_sentences: int = 2) -> List[str]:
    """Split text into chunks (~300-400 words per chunk).

    Bricht bevorzugt an Codeblock- > Absatz- > Satz- > Wortgrenzen, jede Stufe
    wird unabhängig geprüft (kein elif-Fallthrough-Bug mehr, bei dem eine
    zu früh gefundene Absatzgrenze die Prüfung von Satz-/Wortgrenzen verhindert
    hätte). Zusätzlich werden die letzten `overlap_sentences` Sätze eines
    Chunks am Anfang des nächsten wiederholt, damit jeder Chunk sauber mit
    einem Satzanfang beginnt und der Kontext an der Schnittstelle nicht verloren geht.
    """
    chunks = []
    start = 0
    text_length = len(text)
    min_pos = int(chunk_size * 0.3)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            window = text[start:end]

            code_block = window.rfind('```')
            para_break = window.rfind('\n\n')
            sentence_break = window.rfind('. ')
            space_break = window.rfind(' ')

            if code_block != -1 and code_block > min_pos:
                end = start + code_block
            elif para_break != -1 and para_break > min_pos:
                end = start + para_break
            elif sentence_break != -1 and sentence_break > min_pos:
                end = start + sentence_break + 1  # Punkt noch im Chunk behalten
            elif space_break != -1 and space_break > min_pos:
                end = start + space_break
            # sonst: harter Schnitt bei chunk_size (kein brauchbarer Breakpoint gefunden)

        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(chunk_str)

        if end >= text_length:
            break

        # Overlap: start für den nächsten Chunk auf den Beginn der letzten
        # `overlap_sentences` Sätze zurücksetzen, statt exakt bei `end` weiterzumachen.
        next_start = end
        sentence_ends = [m.end() for m in re.finditer(r'\.\s+', text[start:end])]
        if len(sentence_ends) >= overlap_sentences:
            back_offset = sentence_ends[-overlap_sentences]
            candidate_start = start + back_offset
            if candidate_start < next_start:
                next_start = candidate_start

        start = max(start + 1, next_start)

    return chunks

async def get_title_and_summary(chunk: str, url: str) -> Dict[str, str]:
    """Extract title and summary using gpt-4.1-nano."""
    system_prompt = """You are an AI that extracts titles and summaries from documentation chunks.
    Return a JSON object with 'title' and 'summary' keys.
    For the title: Extract or derive a descriptive title.
    For the summary: Create a concise summary of the main points in this chunk."""
    
    async with openai_semaphore:
        try:
            response = await openai_client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"URL: {url}\n\nContent:\n{chunk[:1000]}..."}
                ],
                response_format={ "type": "json_object" }
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error getting title and summary: {e}")
            return {"title": "adesso Information", "summary": "Keine Zusammenfassung verfügbar."}
    
async def get_embedding(text: str) -> List[float]:
    """Get embedding vector using text-embedding-3-large reduced to 1536 dimensions."""
    async with openai_semaphore:
        try:
            response = await openai_client.embeddings.create(
                model="text-embedding-3-large",
                input=text,
                dimensions=1536
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return [0] * 1536

async def process_chunk(chunk: str, chunk_number: int, url: str) -> ProcessedChunk:
    """Process a single chunk of text."""
    extracted = await get_title_and_summary(chunk, url)
    
    # KERN-OPTIMIERUNG: Das Embedding muss Titel, Summary UND Content beinhalten!
    text_to_embed = f"Titel: {extracted['title']}\nZusammenfassung: {extracted['summary']}\nInhalt: {chunk}"
    embedding = await get_embedding(text_to_embed)
    
    metadata = {
        "source": "adesso_website",
        "chunk_size": len(chunk),
        "crawled_at": datetime.now(timezone.utc).isoformat(),
        "url_path": urlparse(url).path
    }
    
    return ProcessedChunk(
        url=url,
        chunk_number=chunk_number,
        title=extracted['title'],
        summary=extracted['summary'],
        content=chunk,
        metadata=metadata,
        embedding=embedding
    )

async def insert_chunk(chunk: ProcessedChunk):
    """Insert a processed chunk into Supabase."""
    try:
        data = {
            "url": chunk.url,
            "chunk_number": chunk.chunk_number,
            "title": chunk.title,
            "summary": chunk.summary,
            "content": chunk.content,
            "metadata": chunk.metadata,
            "embedding": chunk.embedding
        }
        
        result = supabase.table("site_pages").insert(data).execute()
        return result
    except Exception as e:
        print(f"Error inserting chunk: {e}")
        return None

async def process_and_store_document(url: str, markdown: str):
    """Process a document and store its chunks in parallel."""
    chunks = chunk_text(markdown)
    if not chunks:
        return
        
    tasks = [process_chunk(chunk, i, url) for i, chunk in enumerate(chunks)]
    processed_chunks = await asyncio.gather(*tasks)
    
    insert_tasks = [insert_chunk(chunk) for chunk in processed_chunks]
    await asyncio.gather(*insert_tasks)
    print(f"Erfolgreich {len(processed_chunks)} Chunks gespeichert für: {url}")

async def crawl_parallel(urls: List[str], max_concurrent: int = 3):
    """Crawl multiple URLs in parallel with HTML filtering."""
    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        extra_args=["--disable-gpu", "--disable-dev-shm-usage", "--no-sandbox"],
    )
    
    # HTML FILTER: Navigationsleisten, Header, Footer & Skripte filtern
    prunner = PruningContentFilter(threshold=0.45, threshold_type="dynamic", min_word_threshold=5)
    md_generator = DefaultMarkdownGenerator(content_filter=prunner)

    crawl_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        markdown_generator=md_generator,
        excluded_tags=['nav', 'footer', 'header', 'script', 'style', 'aside'],
        # Falls das Mega-Menü von adesso.de nicht sauber in <nav> liegt, hier
        # zusätzlich auf den Hauptinhalt scopen, z.B. css_selector="main"
    )

    crawler = AsyncWebCrawler(config=browser_config)
    await crawler.start()

    try:
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_url(url: str):
            async with semaphore:
                result = await crawler.arun(
                    url=url,
                    config=crawl_config,
                    session_id="session1"
                )
                if result.success:
                    # WICHTIG: fit_markdown (durch PruningContentFilter bereinigt)
                    # hat Priorität. raw_markdown ist der ungefilterte Export
                    # inkl. Nav/Footer/Mega-Menu-Links und dient nur als Fallback,
                    # falls die Filterung mal nichts liefert.
                    fit_md = getattr(result.markdown, 'fit_markdown', "") if result.markdown else ""
                    if fit_md:
                        clean_md = fit_md
                    else:
                        clean_md = result.markdown.raw_markdown if result.markdown else ""
                    
                    await process_and_store_document(url, clean_md)
                else:
                    print(f"Failed: {url} - Error: {result.error_message}")
        
        await asyncio.gather(*[process_url(url) for url in urls])
    finally:
        await crawler.close()

def get_adesso_docs_urls() -> List[str]:
    """Get URLs from adesso sitemap."""
    sitemap_url = "https://www.adesso.de/de/sitemap-de-de.xml"
    try:
        response = requests.get(sitemap_url)
        response.raise_for_status()
        
        root = ElementTree.fromstring(response.content)
        
        # Extract all URLs from the sitemap
        namespace = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        urls = [loc.text for loc in root.findall('.//ns:loc', namespace)]
        
        return urls
    except Exception as e:
        print(f"Error fetching sitemap: {e}")
        return []

async def main():
    urls = get_adesso_docs_urls()
    if not urls:
        print("No URLs found to crawl")
        return
    
    print(f"Found {len(urls)} URLs to crawl")

    # Testlauf mit den ersten 150 URLs
    test_urls = urls[:150]
    print(f"Starte Test-Lauf mit {len(test_urls)} URLs...")

    await crawl_parallel(test_urls)

if __name__ == "__main__":
    asyncio.run(main())