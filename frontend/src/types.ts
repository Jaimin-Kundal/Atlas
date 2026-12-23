// Shapes of the Atlas API responses (backend/api/schemas.py). Only fields the UI reads.

export type Method = "keyword" | "semantic" | "hybrid";
export const METHODS: Method[] = ["keyword", "semantic", "hybrid"];

export interface User {
  email: string;
  role: "admin" | "member";
  organization: { slug: string; name: string };
}

export interface LoginResponse {
  access_token: string;
  expires_in: number;
  user: User;
}

export interface DemoInfo {
  workspaces: { slug: string; name: string }[]; // empty when demo access is off
  searches_per_day: number;
}

export interface Corpus {
  dataset: string;
  revision: string | null;
  license: string | null;
  documents: number;
  first_imported_at: string | null;
  last_imported_at: string | null;
}

export interface Workspace {
  slug: string;
  name: string;
  role: string;
  documents: Record<string, number>;
  total_documents: number;
  chunks: number;
  corpora: Corpus[];
  upload_max_bytes: number;
  upload_extensions: string[];
}

export interface RetrievedChunk {
  rank: number;
  chunk_id: string;
  document_id: string;
  source_id: string;
  source_url: string | null;
  title: string;
  page: number | null;
  section: string | null;
  excerpt: string;
  score: number;
  keyword_rank: number | null;
  semantic_rank: number | null;
}

export interface RetrieveResponse {
  query: string;
  method: Method;
  results: RetrievedChunk[];
  timings: {
    embed_ms: number | null;
    keyword_ms: number | null;
    semantic_ms: number | null;
    fusion_ms: number | null;
    total_ms: number;
  };
}

export interface Citation {
  label: string;
  chunk_id: string;
  document_id: string;
  title: string;
  source_url: string | null;
  page: number | null;
  section: string | null;
}

export interface SearchResponse {
  query: string;
  method: Method;
  answer: string;
  abstained: boolean;
  abstain_reason: string | null;
  citations: Citation[];
  sources: RetrievedChunk[];
  evidence: string;
  best_similarity: number | null;
  model: string | null;
  usage: { input_tokens: number; output_tokens: number } | null;
  timings: Record<string, number>;
}

export interface DocumentItem {
  id: string;
  source_id: string;
  source_url: string | null;
  title: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface Job {
  id: string;
  document_id: string;
  state: string;
  attempts: number;
  max_attempts: number;
  last_error: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentDetail extends DocumentItem {
  chunk_count: number;
  latest_job: Job | null;
  source_metadata: Record<string, unknown>;
}

export interface DocumentList {
  items: DocumentItem[];
  limit: number;
  offset: number;
}

export interface UploadResponse {
  document: DocumentItem;
  job_id: string | null;
  deduplicated: boolean;
}

export interface SourceLink {
  url: string;
  expires_in: number;
  original_url: string | null;
}

export type Metric = "recall@5" | "recall@10" | "mrr@10" | "ndcg@10";
export const METRICS: Metric[] = ["recall@5", "recall@10", "mrr@10", "ndcg@10"];

export interface MethodResult {
  method: Method;
  questions: number;
  means: Record<Metric, number>;
  ci95: Record<Metric, [number, number]>;
  latency_p50_ms: number;
  latency_p95_ms: number;
}

export interface Benchmark {
  available: boolean;
  run: string | null;
  run_at: string | null;
  split: string | null;
  git_commit: string | null;
  git_dirty: boolean | null;
  corpus_documents: number | null;
  corpus_chunks: number | null;
  methods: MethodResult[];
}
