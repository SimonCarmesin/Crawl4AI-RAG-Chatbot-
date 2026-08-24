-- Tabelle löschen, falls sie schon existiert (Achtung: löscht bisherige Testdaten!)
drop table if exists site_pages cascade;
drop function if exists match_site_pages;

-- Enable the pgvector extension
create extension if not exists vector;

-- Create the documentation chunks table (3072 Dimensionen für text-embedding-3-large)
create table site_pages (
    id bigserial primary key,
    url varchar not null,
    chunk_number integer not null,
    title varchar not null,
    summary varchar not null,
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding vector(3072),  -- Angepasst auf 3072 Dimensionen
    created_at timestamp with time zone default timezone('utc'::text, now()) not null,
    
    unique(url, chunk_number)
);

-- Index für Vektorsuche erstellen (HNSW ist moderner & performanter als IVFFlat für große Vektoren)
create index idx_site_pages_embedding on site_pages using hnsw (embedding vector_cosine_ops);

-- Index auf Metadata für Filtermöglichkeiten
create index idx_site_pages_metadata on site_pages using gin (metadata);

-- Such-Funktion für Supabase anpassen (auch hier vector(3072))
create function match_site_pages (
  query_embedding vector(3072),
  match_count int default 10,
  filter jsonb DEFAULT '{}'::jsonb
) returns table (
  id bigint,
  url varchar,
  chunk_number integer,
  title varchar,
  summary varchar,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
#variable_conflict use_column
begin
  return query
  select
    id,
    url,
    chunk_number,
    title,
    summary,
    content,
    metadata,
    1 - (site_pages.embedding <=> query_embedding) as similarity
  from site_pages
  where metadata @> filter
  order by site_pages.embedding <=> query_embedding
  limit match_count;
end;
$$;

-- Row Level Security (RLS) aktivieren
alter table site_pages enable row level security;

-- Lesezugriff für alle erlauben
create policy "Allow public read access"
  on site_pages
  for select
  to public
  using (true);