-- One small Postgres database. Video files stay where they are; only facts about them live here.
create extension if not exists vector;

create table if not exists recordings (
  id           bigint generated always as identity primary key,
  fingerprint  text not null unique,          -- same file, same row, wherever it is stored
  path         text not null,
  title        text not null,
  game         text not null,
  seconds      double precision not null,
  fps          double precision not null,
  width        int not null,
  height       int not null,
  has_audio    boolean not null,
  gaps         jsonb not null default '[]',   -- [[from, to], ...] holes in the timeline
  warnings     jsonb not null default '[]',
  layout       text,                          -- where the star row is, if it is not in the usual place
  added_at     timestamptz not null default now()
);

-- A recording over an hour is read in parts. "starts" includes 30 s shared with the part before.
create table if not exists parts (
  recording_id bigint not null references recordings on delete cascade,
  number       int not null,
  starts       double precision not null,
  own_from     double precision not null,     -- readings before this belong to the part before
  ends         double precision not null,
  primary key (recording_id, number)
);

-- The key makes every step safe to run again: finished work is skipped, changed work is redone.
create table if not exists jobs (
  recording_id bigint not null references recordings on delete cascade,
  stage        text not null,
  part         int not null default 0,
  version      text not null,
  state        text not null check (state in ('running', 'done', 'failed')),
  attempts     int not null default 1,
  error        text not null default '',
  seconds      double precision,
  updated_at   timestamptz not null default now(),
  primary key (recording_id, stage, part, version)
);

create table if not exists observations (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  part         int not null,
  kind         text not null,                 -- stars, word, sign, sound, loud, jump, cut, still, calm, pointed
  value        text not null,
  starts       double precision not null,
  ends         double precision not null,
  score        double precision not null default 1,
  looks        int not null default 1
);
create index if not exists observations_by_time on observations (recording_id, kind, starts);

create table if not exists windows (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  starts       double precision not null,
  ends         double precision not null,
  strength     double precision not null,
  hints        jsonb not null,
  chosen       boolean not null,              -- false = skipped, the budget was spent on stronger ones
  answer       jsonb,                         -- what the video model saw
  model        text,
  unique (recording_id, starts, ends)
);

create table if not exists events (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  name         text not null,
  starts       double precision not null,
  ends         double precision not null,
  confidence   double precision not null,
  data         jsonb not null default '{}'
);
create index if not exists events_by_name on events (name, recording_id, starts);

create table if not exists event_evidence (
  id           bigint generated always as identity primary key,
  event_id     bigint not null references events on delete cascade,
  source       text not null,                 -- screen, sound, motion or video
  detail       text not null,
  at           double precision not null,
  score        double precision not null
);

create table if not exists scenes (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  part         int not null,
  kind         text not null check (kind in ('scene', 'speech')),
  starts       double precision not null,
  ends         double precision not null,
  words        text not null,
  vec          vector,
  embedder     text,
  search       tsvector generated always as (to_tsvector('english', words)) stored
);
create index if not exists scenes_by_words on scenes using gin (search);
create index if not exists scenes_by_time on scenes (recording_id, starts);

-- The answer key a person types in, used only for scoring.
create table if not exists labels (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  name         text not null,
  starts       double precision not null,
  ends         double precision not null,
  labeller     text not null default 'me',
  created_at   timestamptz not null default now()
);

-- "Right" and "wrong" clicks under a result. A wrong clip is not shown again for the same search.
create table if not exists verdicts (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  sentence     text not null,
  events       text not null,                 -- for example "escaped_police > crash"
  starts       double precision not null,
  ends         double precision not null,
  is_right     boolean not null,
  created_at   timestamptz not null default now()
);

-- Clips prepared for YouTube. Nothing goes online before a person has pressed the button.
create table if not exists posts (
  id           bigint generated always as identity primary key,
  recording_id bigint not null references recordings on delete cascade,
  starts       double precision not null,
  ends         double precision not null,
  title        text not null,
  description  text not null,
  tags         jsonb not null default '[]',
  ideas        jsonb not null default '[]',   -- the other titles that were thought of
  thumbnail    double precision not null,     -- a moment of the recording
  pictures     jsonb not null default '[]',   -- other moments that would make a good thumbnail
  fun          double precision not null default 0,
  written_by   text not null,                 -- the video model, or "rules"
  privacy      text not null default 'private' check (privacy in ('private', 'unlisted', 'public')),
  state        text not null default 'draft' check (state in ('draft', 'uploading', 'uploaded', 'dropped')),
  session      text not null default '',      -- where an interrupted upload carries on
  video_id     text not null default '',
  note         text not null default '',
  created_at   timestamptz not null default now(),
  uploaded_at  timestamptz,
  unique (recording_id, starts, ends)
);

create table if not exists model_calls (
  id           bigint generated always as identity primary key,
  recording_id bigint references recordings on delete cascade,
  stage        text not null,
  model        text not null,
  tokens_in    int not null,
  tokens_out   int not null,
  usd          double precision not null,
  seconds      double precision not null,
  ok           boolean not null,
  error        text not null default '',
  created_at   timestamptz not null default now()
);

create table if not exists searches (
  id           bigint generated always as identity primary key,
  sentence     text not null,
  plan         jsonb not null,
  answer       jsonb not null,
  seconds      double precision not null,
  created_at   timestamptz not null default now()
);

create table if not exists eval_runs (
  id           bigint generated always as identity primary key,
  kind         text not null,                 -- events or searches
  note         text not null default '',
  versions     jsonb not null,
  scores       jsonb not null,
  created_at   timestamptz not null default now()
);
