import { useCallback, useEffect, useRef, useState } from "react";

/** Current location hash as a path, e.g. "#/s/abc" -> "/s/abc". */
export function useHashRoute(): string {
  const read = () => window.location.hash.replace(/^#/, "") || "/";
  const [path, setPath] = useState(read);
  useEffect(() => {
    const on = () => setPath(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return path;
}

export const go = (path: string) => { window.location.hash = path; };

/** Load data and keep refreshing it every `intervalMs` while `active(data)` is true. */
export function usePolling<T>(load: () => Promise<T>, active: (data: T | null) => boolean, intervalMs = 2000) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;
  const activeRef = useRef(active);
  activeRef.current = active;

  const refresh = useCallback(async () => {
    try {
      const d = await loadRef.current();
      setData(d);
      setError(null);
      return d;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    }
  }, []);

  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      const d = await refresh();
      if (!stop && activeRef.current(d)) timer = window.setTimeout(tick, intervalMs);
    };
    tick();
    return () => { stop = true; window.clearTimeout(timer); };
  }, [refresh, intervalMs]);

  /** Resume polling after an action changed the server state. */
  const kick = useCallback((d: T) => {
    setData(d);
    if (activeRef.current(d)) {
      const tick = async () => {
        const n = await refresh();
        if (activeRef.current(n)) window.setTimeout(tick, intervalMs);
      };
      window.setTimeout(tick, intervalMs);
    }
  }, [refresh, intervalMs]);

  return { data, error, refresh, kick, setData };
}

export function useElapsed(running: boolean): number {
  const [start, setStart] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!running) { setStart(null); return; }
    setStart(Date.now());
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [running]);
  return start ? Math.max(0, Math.round((now - start) / 1000)) : 0;
}

export const fmtDate = (epochSeconds: number) =>
  new Date(epochSeconds * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
