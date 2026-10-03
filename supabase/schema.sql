-- Run in your Supabase project's SQL Editor before starting Atlas.
-- Supabase Auth creates and manages auth.users; do not store passwords here.
begin;

create table if not exists public.atlas_documents (
    id uuid primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    source text not null,
    filename text not null,
    source_type text not null check (source_type in ('pdf', 'markdown', 'text', 'web')),
    storage_path text,
    original_url text,
    byte_size bigint not null default 0 check (byte_size >= 0),
    revision uuid not null,
    chunks jsonb not null default '[]'::jsonb check (jsonb_typeof(chunks) = 'array'),
    chunk_count integer generated always as (jsonb_array_length(chunks)) stored,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (user_id, source),
    constraint own_storage_path check (
        storage_path is null or split_part(storage_path, '/', 1) = user_id::text
    )
);
create index if not exists atlas_documents_user_id on public.atlas_documents(user_id);
alter table public.atlas_documents enable row level security;
revoke all on public.atlas_documents from anon;
grant select, insert, update, delete on public.atlas_documents to authenticated;

drop policy if exists atlas_documents_select on public.atlas_documents;
create policy atlas_documents_select on public.atlas_documents for select to authenticated
    using ((select auth.uid()) = user_id);
drop policy if exists atlas_documents_insert on public.atlas_documents;
create policy atlas_documents_insert on public.atlas_documents for insert to authenticated
    with check ((select auth.uid()) = user_id);
drop policy if exists atlas_documents_update on public.atlas_documents;
create policy atlas_documents_update on public.atlas_documents for update to authenticated
    using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
drop policy if exists atlas_documents_delete on public.atlas_documents;
create policy atlas_documents_delete on public.atlas_documents for delete to authenticated
    using ((select auth.uid()) = user_id);

insert into storage.buckets (id, name, public, file_size_limit)
values ('atlas-documents', 'atlas-documents', false, 20971520)
on conflict (id) do update set public = false, file_size_limit = 20971520;

drop policy if exists atlas_files_select on storage.objects;
create policy atlas_files_select on storage.objects for select to authenticated
    using (bucket_id = 'atlas-documents' and (storage.foldername(name))[1] = (select auth.uid())::text);
drop policy if exists atlas_files_insert on storage.objects;
create policy atlas_files_insert on storage.objects for insert to authenticated
    with check (bucket_id = 'atlas-documents' and (storage.foldername(name))[1] = (select auth.uid())::text);
drop policy if exists atlas_files_delete on storage.objects;
create policy atlas_files_delete on storage.objects for delete to authenticated
    using (bucket_id = 'atlas-documents' and (storage.foldername(name))[1] = (select auth.uid())::text);

commit;
