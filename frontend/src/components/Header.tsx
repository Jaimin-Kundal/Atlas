import type { User, Workspace } from "../types";

export type Page = "search" | "documents" | "playground";

const PAGES: { id: Page; label: string }[] = [
  { id: "search", label: "Search" },
  { id: "documents", label: "Documents" },
  { id: "playground", label: "Retrieval playground" },
];

interface Props {
  user: User;
  workspace: Workspace | null;
  page: Page;
  onNavigate: (page: Page) => void;
  onSignOut: () => void;
}

export default function Header({ user, workspace, page, onNavigate, onSignOut }: Props) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3">
        <span className="text-lg font-semibold tracking-tight text-slate-900">Atlas</span>

        <div
          className="flex min-w-0 items-center gap-2 rounded-md bg-indigo-50 px-3 py-1 text-sm"
          aria-label="Active workspace"
        >
          <span className="text-slate-500">Workspace</span>
          <span className="truncate font-medium text-indigo-900">
            {workspace?.name ?? user.organization.name}
          </span>
          <span className="rounded bg-white px-1.5 py-0.5 text-xs font-medium text-slate-700 ring-1 ring-slate-200">
            {user.role}
          </span>
        </div>

        <nav aria-label="Main" className="flex gap-1">
          {PAGES.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => onNavigate(p.id)}
              aria-current={page === p.id ? "page" : undefined}
              className={`rounded-md px-3 py-1.5 text-sm font-medium ${
                page === p.id
                  ? "bg-slate-900 text-white"
                  : "text-slate-700 hover:bg-slate-100"
              }`}
            >
              {p.label}
            </button>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-3 text-sm">
          <span className="hidden text-slate-500 sm:inline">{user.email}</span>
          <button
            type="button"
            onClick={onSignOut}
            className="rounded-md px-2 py-1 text-slate-700 ring-1 ring-slate-300 hover:bg-slate-100"
          >
            Sign out
          </button>
        </div>
      </div>
    </header>
  );
}
