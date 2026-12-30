import { createContext, lazy, Suspense, useContext, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { useApi, type Config } from "./api";
import { Failure, Loading } from "./components/ui";

// Pages load on demand to keep the first view light
const Overview = lazy(() => import("./pages/Overview"));
const Assess = lazy(() => import("./pages/Assess"));
const Explain = lazy(() => import("./pages/Explain"));
const Portfolio = lazy(() => import("./pages/Portfolio"));
const Models = lazy(() => import("./pages/Models"));
const Analyst = lazy(() => import("./pages/Analyst"));

const ConfigContext = createContext<Config | null>(null);
export const useConfig = () => useContext(ConfigContext)!;

const LINKS = [["/", "Executive overview"], ["/assess", "Credit assessment"], ["/explain", "Explainability"], ["/portfolio", "Portfolio analytics"], ["/models", "Model performance"], ["/analyst", "AI credit analyst"]];

const savedTheme = () => { try { return localStorage.getItem("theme"); } catch { return null; } };

export default function App() {
  const config = useApi<Config>("/api/config"), { pathname, search } = useLocation();
  const [theme, setTheme] = useState(savedTheme() ?? (window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  useEffect(() => { document.documentElement.dataset.theme = theme; try { localStorage.setItem("theme", theme); } catch { /* storage may be blocked */ } }, [theme]);
  useEffect(() => { window.scrollTo?.(0, 0); }, [pathname]);
  // Keep the selected borrower when moving between the pages that use one
  const keep = ["/explain", "/analyst"], query = keep.includes(pathname) ? search : "";
  return <div className="shell">
    <nav className="nav" aria-label="Main">
      <div className="brand">CreditWise AI</div>
      {LINKS.map(([to, name]) => <NavLink key={to} to={to + (keep.includes(to) ? query : "")} end={to === "/"}>{name}</NavLink>)}
      <footer><span>{config.data && `${config.data.model.name} v${config.data.model.version}`}</span>
        <button onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "Light theme" : "Dark theme"}</button></footer>
    </nav>
    <main>
      {config.error ? <Failure text={config.error} /> : !config.data ? <Loading /> : <ConfigContext.Provider value={config.data}>
        <Suspense fallback={<Loading />}><Routes>
          <Route path="/" element={<Overview />} /><Route path="/assess" element={<Assess />} /><Route path="/explain" element={<Explain />} />
          <Route path="/portfolio" element={<Portfolio />} /><Route path="/models" element={<Models />} /><Route path="/analyst" element={<Analyst />} />
          <Route path="*" element={<p>This page does not exist. Choose one from the menu.</p>} />
        </Routes></Suspense>
        <p className="notice">{config.data.disclaimer}</p>
      </ConfigContext.Provider>}
    </main>
  </div>;
}
