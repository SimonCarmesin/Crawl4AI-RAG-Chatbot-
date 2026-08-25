DROP TABLE IF EXISTS site_pages CASCADE;
DROP FUNCTION IF EXISTS match_site_pages CASCADE;
DROP FUNCTION IF EXISTS match_site_pages_hybrid CASCADE;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE site_pages (
    id BIGSERIAL PRIMARY KEY,
    url VARCHAR NOT NULL,
    chunk_number INTEGER NOT NULL,
    title VARCHAR NOT NULL,
    summary VARCHAR NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding VECTOR(1536),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    
    UNIQUE(url, chunk_number)
);

-- HNSW-Index für schnelle Vektorsuche
CREATE INDEX idx_site_pages_embedding ON site_pages USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_site_pages_metadata ON site_pages USING gin (metadata);

-- Volltext-Index für Keyword-Suche auf Titel, Summary und Content
CREATE INDEX idx_site_pages_fts ON site_pages USING gin (
  to_tsvector('german', coalesce(title, '') || ' ' || coalesce(summary, '') || ' ' || content)
);

-- Hybrid Search Funktion (Vector + BM25 mit Reciprocal Rank Fusion)
CREATE OR REPLACE FUNCTION match_site_pages_hybrid(
  query_text TEXT,
  query_embedding VECTOR(1536),
  match_count INT DEFAULT 20,
  rrf_k INT DEFAULT 60
)
RETURNS TABLE (
  id BIGINT,
  url VARCHAR,
  chunk_number INTEGER,
  title VARCHAR,
  summary VARCHAR,
  content TEXT,
  score FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  WITH vector_matches AS (
    SELECT 
      site_pages.id,
      ROW_NUMBER() OVER (ORDER BY site_pages.embedding <=> query_embedding) AS rank
    FROM site_pages
    ORDER BY site_pages.embedding <=> query_embedding
    LIMIT match_count * 2
  ),
  text_matches AS (
    SELECT 
      site_pages.id,
      ROW_NUMBER() OVER (
        ORDER BY ts_rank_cd(
          to_tsvector('german', coalesce(site_pages.title, '') || ' ' || coalesce(site_pages.summary, '') || ' ' || site_pages.content), 
          plainto_tsquery('german', query_text)
        ) DESC
      ) AS rank
    FROM site_pages
    WHERE to_tsvector('german', coalesce(site_pages.title, '') || ' ' || coalesce(site_pages.summary, '') || ' ' || site_pages.content) @@ plainto_tsquery('german', query_text)
    LIMIT match_count * 2
  )
  SELECT
    p.id,
    p.url,
    p.chunk_number,
    p.title,
    p.summary,
    p.content,
    (COALESCE(1.0 / (rrf_k + v.rank), 0.0) + COALESCE(1.0 / (rrf_k + t.rank), 0.0))::FLOAT AS score
  FROM site_pages p
  LEFT JOIN vector_matches v ON p.id = v.id
  LEFT JOIN text_matches t ON p.id = t.id
  WHERE v.id IS NOT NULL OR t.id IS NOT NULL
  ORDER BY score DESC
  LIMIT match_count;
END;
$$;