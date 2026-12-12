create schema lens_private;
revoke all on schema lens_private from public, anon, authenticated;
create table lens_private.reviewers (
  key_hash text primary key check (key_hash ~ '^[0-9a-f]{64}$'),
  enabled boolean not null default true,
  last_access timestamptz,
  extraction_requests bigint not null default 0,
  export_requests bigint not null default 0
);
alter table lens_private.reviewers enable row level security;
revoke all on lens_private.reviewers from public, anon, authenticated;

-- Only the server has the HMAC key. The database stores a second digest.
create function public.lens_access(proof text, operation text)
returns boolean language plpgsql security definer set search_path = '' as $$
begin
  if operation not in ('review','preview','extract','export','ready','sample') or proof !~ '^[0-9a-f]{64}$' then
    return false;
  end if;
  update lens_private.reviewers set
    last_access = now(),
    extraction_requests = extraction_requests + (operation = 'extract')::int,
    export_requests = export_requests + (operation = 'export')::int
  where enabled and key_hash = encode(sha256(convert_to(proof,'UTF8')), 'hex');
  return found;
end;
$$;
revoke all on function public.lens_access(text,text) from public, authenticated;
grant execute on function public.lens_access(text,text) to anon;
