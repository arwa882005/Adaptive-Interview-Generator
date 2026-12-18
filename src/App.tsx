import { useEffect, useState } from "react";
import { api } from "./api";
import { useHashRoute } from "./hooks";
import type { Health } from "./types";
import Home from "./screens/Home";
import Session from "./screens/Session";
import ReportScreen from "./screens/Report";

function ModelStatus() {
  const [h, setH] = useState<Health | null>(null);
  const [down, setDown] = useState(false);
  useEffect(() => {
    let t: number;
    const tick = async () => {
      try {
        const r = await api.health();
        setH(r); setDown(false);
        t = window.setTimeout(tick, r.models.qwen === "ready" ? 15000 : 4000);
      } catch {
        setDown(true);
        t = window.setTimeout(tick, 5000);
      }
    };
    tick();
    return () => window.clearTimeout(t);
  }, []);

  if (down) return <div className="model-status"><span className="dot failed" />Server not reachable</div>;
  if (!h) return <div className="model-status"><span className="dot" />Checking models…</div>;
  const q = h.models.qwen;
  const label = q === "ready" ? (h.models.mock ? "Mock models (test mode)" : "Models ready")
    : q === "loading" ? "Loading models, about 2 minutes"
    : q === "failed" ? "Models failed to load" : "Models not loaded";
  return (
    <div className="model-status" title={h.models.error ?? undefined}>
      <span className={`dot ${q === "ready" ? "ready" : q === "loading" ? "loading" : q === "failed" ? "failed" : ""}`} />
      {label}
    </div>
  );
}

export default function App() {
  const path = useHashRoute();
  const report = path.match(/^\/s\/([\w-]+)\/report$/);
  const session = path.match(/^\/s\/([\w-]+)$/);
  return (
    <>
      <header className="topbar">
        <a className="brand" href="#/">Adaptive Interview <span>technical screening</span></a>
        <ModelStatus />
      </header>
      {report ? <ReportScreen id={report[1]} /> : session ? <Session id={session[1]} key={session[1]} /> : <Home />}
    </>
  );
}
