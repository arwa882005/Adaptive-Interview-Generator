import { api } from "../api";
import { usePolling } from "../hooks";
import type { SessionView } from "../types";
import Interview from "./Interview";
import Review from "./Review";

const busy = (s: SessionView | null) =>
  !s || s.status === "extracting" || s.awaiting === "interviewer" || (!s.models.ready && s.status === "in_progress");

export default function Session({ id }: { id: string }) {
  const { data: s, error, kick } = usePolling(() => api.session(id), busy);
  if (!s) {
    return <main className="narrow">{error ? <p className="notice error">{error}</p> : <p className="faint">Loading interview…</p>}</main>;
  }
  if (s.status === "extracting" || s.status === "review") return <Review s={s} onChange={kick} />;
  return <Interview s={s} onChange={kick} connectionError={error} />;
}
