import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { api, browserUrl, type Client } from "../api";
import ErrorNotice from "../components/ErrorNotice";
import { bytes, dateTime } from "../format";
import type { DocumentDetail, DocumentItem, Job, Workspace } from "../types";

const PAGE_SIZE = 50;
const JOB_POLL_MS = 2000;
const FINAL_JOB_STATES = new Set(["succeeded", "failed"]);

const STATUS_STYLE: Record<string, string> = {
  indexed: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  pending: "bg-slate-50 text-slate-700 ring-slate-200",
  processing: "bg-sky-50 text-sky-800 ring-sky-200",
  failed: "bg-red-50 text-red-800 ring-red-200",
};

function StatusBadge({ status }: { status: string }) {
  return (
    <span className={`rounded px-1.5 py-0.5 text-xs font-medium ring-1 ${STATUS_STYLE[status] ?? STATUS_STYLE.pending}`}>
      {status}
    </span>
  );
}

interface Props {
  client: Client;
  isAdmin: boolean;
  workspace: Workspace | null;
  onChanged: () => void;
}

export default function Documents({ client, isAdmin, workspace, onChanged }: Props) {
  const [offset, setOffset] = useState(0);
  const [items, setItems] = useState<DocumentItem[] | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const [selected, setSelected] = useState<DocumentDetail | null>(null);
  const [detailError, setDetailError] = useState<unknown>(null);
  const [lookupId, setLookupId] = useState("");

  const loadPage = useCallback(
    (at: number) => {
      api.documents(client, PAGE_SIZE, at).then(
        (page) => {
          setItems(page.items);
          setListError(null);
        },
        (err) => setListError(err),
      );
    },
    [client],
  );

  useEffect(() => loadPage(offset), [loadPage, offset]);

  const open = useCallback(
    async (id: string) => {
      setDetailError(null);
      setSelected(null);
      try {
        setSelected(await api.document(client, id));
      } catch (err) {
        setDetailError(err);
      }
    },
    [client],
  );

  function lookup(event: FormEvent) {
    event.preventDefault();
    if (lookupId.trim()) void open(lookupId.trim());
  }

  const changed = () => {
    loadPage(offset);
    onChanged();
  };

  const counts = workspace
    ? Object.entries(workspace.documents)
        .map(([status, n]) => `${n} ${status}`)
        .join(", ")
    : null;

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <section aria-label="Document list" className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h1 className="text-base font-semibold text-slate-900">Documents</h1>
          {workspace && (
            <p className="text-sm text-slate-600">
              {workspace.total_documents} documents ({counts}), {workspace.chunks} chunks
            </p>
          )}
        </div>

        {isAdmin && workspace && <Upload client={client} workspace={workspace} onUploaded={changed} />}

        <ErrorNotice error={listError} />
        {items && items.length === 0 && <p className="text-sm text-slate-600">No documents yet.</p>}
        {items && items.length > 0 && (
          <ul className="divide-y divide-slate-100 rounded-md bg-white ring-1 ring-slate-200">
            {items.map((doc) => (
              <li key={doc.id}>
                <button
                  type="button"
                  onClick={() => void open(doc.id)}
                  aria-current={selected?.id === doc.id ? "true" : undefined}
                  className={`flex w-full items-center gap-3 px-3 py-2 text-left text-sm hover:bg-slate-50 ${
                    selected?.id === doc.id ? "bg-indigo-50" : ""
                  }`}
                >
                  <span className="min-w-0 flex-1 truncate text-slate-900">{doc.title}</span>
                  <StatusBadge status={doc.status} />
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="flex items-center gap-2 text-sm">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            className="rounded-md px-3 py-1 ring-1 ring-slate-300 disabled:opacity-40"
          >
            Previous
          </button>
          <button
            type="button"
            disabled={!items || items.length < PAGE_SIZE}
            onClick={() => setOffset(offset + PAGE_SIZE)}
            className="rounded-md px-3 py-1 ring-1 ring-slate-300 disabled:opacity-40"
          >
            Next
          </button>
          {items && items.length > 0 && (
            <span className="text-slate-500">
              {offset + 1}–{offset + items.length}
            </span>
          )}
        </div>
      </section>

      <section aria-label="Document details" className="space-y-3">
        <form onSubmit={lookup} className="flex gap-2">
          <label htmlFor="doc-id" className="sr-only">
            Open a document by ID
          </label>
          <input
            id="doc-id"
            type="text"
            placeholder="Open a document by ID"
            value={lookupId}
            onChange={(e) => setLookupId(e.target.value)}
            className="min-w-0 flex-1 rounded-md border border-slate-300 px-3 py-1.5 font-mono text-xs"
          />
          <button type="submit" className="rounded-md px-3 py-1.5 text-sm ring-1 ring-slate-300 hover:bg-slate-100">
            Open
          </button>
        </form>
        <ErrorNotice error={detailError} />
        {selected ? (
          <Detail
            key={selected.id}
            client={client}
            doc={selected}
            isAdmin={isAdmin}
            onDeleted={() => {
              setSelected(null);
              changed();
            }}
          />
        ) : (
          !detailError && <p className="text-sm text-slate-600">Select a document to see its details.</p>
        )}
      </section>
    </div>
  );
}

function Detail({
  client,
  doc,
  isAdmin,
  onDeleted,
}: {
  client: Client;
  doc: DocumentDetail;
  isAdmin: boolean;
  onDeleted: () => void;
}) {
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const meta = doc.source_metadata;
  const job = doc.latest_job;

  async function openOriginal() {
    setError(null);
    try {
      const link = await api.sourceLink(client, doc.id);
      window.open(browserUrl(link.url), "_blank", "noopener,noreferrer");
    } catch (err) {
      setError(err);
    }
  }

  async function remove() {
    if (!window.confirm(`Delete "${doc.title}"? Its chunks and stored file are removed too.`)) return;
    setBusy(true);
    setError(null);
    try {
      await api.deleteDocument(client, doc.id);
      onDeleted();
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  }

  const facts: [string, string | number | null | undefined][] = [
    ["Status", doc.status],
    ["Chunks", doc.chunk_count],
    ["Source ID", doc.source_id],
    ["Dataset", meta.dataset as string | undefined],
    ["Revision", typeof meta.revision === "string" ? meta.revision.slice(0, 12) : undefined],
    ["License", meta.license as string | undefined],
    ["Imported", meta.imported_at ? dateTime(String(meta.imported_at)) : undefined],
    ["Added", dateTime(doc.created_at)],
    ["Latest job", job ? `${job.state} (attempt ${job.attempts} of ${job.max_attempts})` : "none"],
  ];

  return (
    <article className="space-y-3 rounded-md bg-white p-4 text-sm ring-1 ring-slate-200">
      <h2 className="font-semibold text-slate-900">{doc.title}</h2>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
        {facts
          .filter(([, value]) => value !== undefined && value !== null && value !== "")
          .map(([name, value]) => (
            <div key={name} className="contents">
              <dt className="text-slate-500">{name}</dt>
              <dd className="break-all text-slate-900">{value}</dd>
            </div>
          ))}
      </dl>
      {job?.last_error && (
        <p className="rounded bg-red-50 px-2 py-1 text-xs text-red-800">Last error: {job.last_error}</p>
      )}
      <ErrorNotice error={error} />
      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={() => void openOriginal()} className="rounded-md px-3 py-1.5 ring-1 ring-slate-300 hover:bg-slate-100">
          Open stored original
        </button>
        {doc.source_url && (
          <a
            href={doc.source_url}
            target="_blank"
            rel="noreferrer noopener"
            className="rounded-md px-3 py-1.5 ring-1 ring-slate-300 hover:bg-slate-100"
          >
            Public source page
          </a>
        )}
        {isAdmin && (
          <button
            type="button"
            onClick={() => void remove()}
            disabled={busy}
            className="ml-auto rounded-md px-3 py-1.5 text-red-700 ring-1 ring-red-300 hover:bg-red-50 disabled:opacity-60"
          >
            {busy ? "Deleting…" : "Delete"}
          </button>
        )}
      </div>
    </article>
  );
}

function Upload({
  client,
  workspace,
  onUploaded,
}: {
  client: Client;
  workspace: Workspace;
  onUploaded: () => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const tooBig = file !== null && file.size > workspace.upload_max_bytes;

  // Follow the ingestion job until it finishes, so the admin sees it get indexed.
  useEffect(() => {
    if (!job || FINAL_JOB_STATES.has(job.state)) return;
    const timer = window.setTimeout(() => {
      api.job(client, job.id).then((next) => {
        setJob(next);
        if (FINAL_JOB_STATES.has(next.state)) onUploaded();
      }, setError);
    }, JOB_POLL_MS);
    return () => window.clearTimeout(timer);
  }, [client, job, onUploaded]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file || tooBig) return;
    setError(null);
    setMessage(null);
    setJob(null);
    try {
      const res = await api.upload(client, file);
      if (res.deduplicated || !res.job_id) {
        setMessage(`"${res.document.title}" is already in this workspace with identical content.`);
      } else {
        setMessage(`"${res.document.title}" uploaded and queued for indexing.`);
        setJob(await api.job(client, res.job_id));
      }
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      onUploaded();
    } catch (err) {
      setError(err);
    }
  }

  return (
    <form onSubmit={submit} aria-label="Upload a document" className="space-y-2 rounded-md bg-white p-3 text-sm ring-1 ring-slate-200">
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor="upload-file" className="font-medium text-slate-800">
          Upload (admin)
        </label>
        <input
          id="upload-file"
          ref={inputRef}
          type="file"
          accept={workspace.upload_extensions.join(",")}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="min-w-0 flex-1 text-sm"
        />
        <button
          type="submit"
          disabled={!file || tooBig}
          className="rounded-md bg-slate-900 px-3 py-1.5 font-medium text-white disabled:opacity-40"
        >
          Upload
        </button>
      </div>
      <p className="text-xs text-slate-500">
        {workspace.upload_extensions.join(", ")}; up to {bytes(workspace.upload_max_bytes)}.
      </p>
      {tooBig && <p role="alert" className="text-xs text-red-700">That file is larger than the limit.</p>}
      {message && <p role="status" className="text-slate-700">{message}</p>}
      {job && (
        <p role="status" className="text-slate-700">
          Ingestion job: <strong>{job.state}</strong>
          {job.last_error && <> ({job.last_error})</>}
        </p>
      )}
      <ErrorNotice error={error} />
    </form>
  );
}
