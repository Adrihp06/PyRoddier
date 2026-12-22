import { useState, useLayoutEffect } from "react";
import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import * as Dialog from "@radix-ui/react-dialog";
import {
  Activity,
  ArrowRight,
  Check,
  ChevronRight,
  CircleHelp,
  Download,
  FileChartColumn,
  FilePlus2,
  FolderOpen,
  LoaderCircle,
  Maximize2,
  Plus,
  RotateCcw,
  Save,
  ScanLine,
  Telescope,
  X,
} from "lucide-react";
import "./style.css";

const author = "Adrián Hernández Padrón";
const preset = {
  aperture: 1500,
  focal: 12000,
  pitch: 13.5,
  binning: 1,
  wavelength: 555,
};
type Profile = typeof preset;
type Frame = {
  name: string;
  preview: string;
  width: number;
  height: number;
  radius: number | null;
  level: number | null;
};
type Side = "intra" | "extra";
type Result = {
  rms: number;
  pv: number;
  peak: number;
  wr_psf: boolean;
  psf_z4_extra_nm: number;
  diameter_px: number;
  elapsed: number;
  front: string;
  interferogram: string;
  psf: string;
  ideal: string;
  active: boolean[];
  names: string[];
  coeff_nm: number[];
  samples: number;
  wavelength_nm: number;
  lo: number;
  hi: number;
  motor: string;
  fringes: number;
  intensity: number;
  horizontal: boolean;
  extraction?: { native: boolean; defocus_mm: number };
};
type Reference = { name: string; values: number[] };
const fmt = (n: number, d = 2) =>
  n.toLocaleString("es-ES", {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  });
const fields: [keyof Profile, string, string][] = [
  ["aperture", "Apertura", "mm"],
  ["focal", "Distancia focal", "mm"],
  ["pitch", "Píxel físico", "µm"],
  ["binning", "Binning", "×"],
  ["wavelength", "Longitud de onda", "nm"],
];

function About() {
  return (
    <Dialog.Root>
      <Dialog.Trigger className="credit">
        <CircleHelp /> Autor · {author}
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="overlay" />
        <Dialog.Content className="modal">
          <Dialog.Close className="close" aria-label="Cerrar">
            <X />
          </Dialog.Close>
          <Dialog.Title>PyRoddier</Dialog.Title>
          <Dialog.Description>
            Análisis del frente de onda por el test de Roddier
          </Dialog.Description>
          <h3>Autor</h3>
          <strong>{author}</strong>
          <p>
            Proyecto iniciado como Trabajo de Fin de Máster de Astrofísica de la
            Universidad de Granada, en colaboración con el Instituto de
            Astrofísica de Andalucía (IAA-CSIC).
          </p>
          <h3>Referencia para publicaciones</h3>
          <p>
            Hernández Padrón, A. PyRoddier: análisis del frente de onda mediante
            el test de Roddier. Software, v1.1.1.
          </p>
          <code>github.com/Adrihp06/PyRoddier</code>
          <p>© {author} · Licencia MIT</p>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function Figure({
  label,
  src,
  caption,
}: {
  label: string;
  src: string;
  caption: string;
}) {
  return (
    <Dialog.Root>
      <Dialog.Trigger className="figure">
        <span>
          {label}
          <Maximize2 />
        </span>
        <img src={src} alt={label} />
        <small className="flex items-center gap-2">
          {label === "Camino óptico" && (
            <span
              style={{
                width: 55,
                padding: 0,
                height: 6,
                borderRadius: 6,
                background:
                  "linear-gradient(90deg,#211847,#4348ae,#0a9eb2,#68dba6,#f1de78,#f88443,#cf3156)",
              }}
            />
          )}
          {caption}
        </small>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="overlay" />
        <Dialog.Content className="modal enlarged">
          <Dialog.Close className="close" aria-label="Cerrar">
            <X />
          </Dialog.Close>
          <Dialog.Title>{label}</Dialog.Title>
          <img src={src} alt={label} />
          <Dialog.Description>{caption}</Dialog.Description>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function App() {
  const [dark, setDark] = useState(
    () => localStorage.getItem("appearance") !== "light",
  );
  useLayoutEffect(() => {
    document.documentElement.dataset.appearance = dark ? "dark" : "light";
    localStorage.setItem("appearance", dark ? "dark" : "light");
  }, [dark]);
  const [frames, setFrames] = useState<Partial<Record<Side, Frame>>>({});
  const [profile, setProfile] = useState<Profile>(preset);
  const [profiles, setProfiles] = useState<Record<string, Profile>>(() =>
    JSON.parse(localStorage.getItem("profiles") || "{}"),
  );
  const [saveName, setSaveName] = useState("");
  const [saving, setSaving] = useState(false);
  const [result, setResult] = useState<Result>();
  const [initial, setInitial] = useState<boolean[]>([]);
  const [ref, setRef] = useState<Reference>();
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [page, setPage] = useState<"inputs" | "results" | "modes">("inputs");
  const [ideal, setIdeal] = useState(false);
  const ready = frames.intra && frames.extra;
  const r = result;
  async function request<T>(
    op: string,
    params: object,
    receive: (data: T) => void,
  ) {
    if (busy) return;
    setBusy(op);
    setMessage("");
    setError("");
    try {
      const data = await invoke<(T & { error?: string }) | null>("process", {
        op,
        params,
      });
      if (data?.error) throw new Error(data.error);
      if (data) receive(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }
  function invalidate() {
    setResult(undefined);
    setRef(undefined);
    setPage("inputs");
  }
  function load(side: Side) {
    request<Frame>(side, {}, (data) => {
      invalidate();
      setFrames({ ...frames, [side]: data });
    });
  }
  function compute(op: string) {
    request<Result>(op, profile, (q) => {
      setResult(q);
      setInitial(q.active);
      setIdeal(false);
      setRef(undefined);
      setPage("results");
    });
  }
  function render(change: Partial<Result>) {
    if (r)
      request<Result>(
        "render",
        {
          active: r.active,
          wr_psf: r.wr_psf,
          fringes: r.fringes,
          intensity: r.intensity,
          horizontal: r.horizontal,
          ...change,
        },
        setResult,
      );
  }
  function saveProfile() {
    const name = saveName.trim();
    if (!name || name === "T150" || name in profiles) return;
    const next = { ...profiles, [name]: profile };
    localStorage.setItem("profiles", JSON.stringify(next));
    setProfiles(next);
    setSaving(false);
    setSaveName("");
    setMessage("Perfil guardado: " + name);
  }
  const allProfiles: Record<string, Profile> = { T150: preset, ...profiles };
  const selected =
    Object.keys(allProfiles).find((key) =>
      fields.every(([k]) => profile[k] === allProfiles[key][k]),
    ) || "";
  const valid =
    Object.values(profile).every((n) => Number.isFinite(n) && n > 0) &&
    Number.isInteger(profile.binning);
  const max = r
    ? Math.max(
        0.0000001,
        ...r.coeff_nm.map((v, i) => (r.active[i] ? Math.abs(v) : 0)),
      )
    : 1;
  return (
    <div className="shell">
      <header>
        <div className="brand">PyRoddier</div>
        <nav>
          {(
            [
              ["inputs", "Tomas"],
              ["results", "Frente de onda"],
              ["modes", "Zernike"],
            ] as const
          ).map(([id, title]) => (
            <button
              key={id}
              disabled={!!busy || (id !== "inputs" && !r)}
              className={page === id ? "current" : ""}
              onClick={() => setPage(id)}
            >
              {title}
            </button>
          ))}
        </nav>
        <div className="actions">
          <button
            className="outline"
            disabled={!!busy}
            onClick={() => compute("opd")}
          >
            <FolderOpen />
            Abrir OPD
          </button>
          <button
            className="outline"
            disabled={!!busy}
            onClick={() =>
              request("reset", {}, () => {
                setFrames({});
                invalidate();
              })
            }
          >
            <Plus />
            Nueva sesión
          </button>
          <button className="theme" onClick={() => setDark(!dark)}>
            {dark ? "Modo claro" : "Modo oscuro"}
          </button>
        </div>
      </header>
      <main>
        <fieldset disabled={!!busy}>
          {page === "inputs" ? (
            <>
              <div className="title">
                <div>
                  <label>Test de Roddier · Imágenes FITS</label>
                  <h1>Preparar observación</h1>
                </div>
                <div className="status">
                  <i className={ready ? "on" : ""} />
                  {Number(!!frames.intra) + Number(!!frames.extra)} de 2 tomas
                </div>
              </div>
              <div className="workspace">
                <div className="pair">
                  {(["intra", "extra"] as const).map((side, i) => {
                    const f = frames[side];
                    return (
                      <section className="card capture" key={side}>
                        <h2>
                          <span className="badge">0{i + 1}</span>
                          {i ? "Extrafocal" : "Intrafocal"}
                          {f && <Check className="ml-auto loaded" />}
                        </h2>
                        <button
                          className="imagewell"
                          onClick={() => load(side)}
                        >
                          {f ? (
                            <img src={f.preview} alt={f.name} />
                          ) : (
                            <>
                              <div className={"target " + side}>
                                <FilePlus2 />
                              </div>
                              <b>Abrir {side}focal</b>
                              <small>FITS · FIT · FTS</small>
                            </>
                          )}
                        </button>
                        {f ? (
                          <div className="details">
                            <b title={f.name}>{f.name}</b>
                            <small>
                              {f.width} × {f.height} px ·{" "}
                              {i ? "Giro 180°" : "Original"}
                            </small>
                            <div className="readings">
                              <span>
                                Radio{" "}
                                <strong>
                                  {f.radius ? fmt(f.radius) + " px" : "—"}
                                </strong>
                              </span>
                              <span>
                                Umbral{" "}
                                <strong>
                                  {f.level != null
                                    ? fmt(f.level, 1) + " ADU"
                                    : "—"}
                                </strong>
                              </span>
                            </div>
                          </div>
                        ) : (
                          <p>
                            {i
                              ? "Después del foco. El giro de 180° es automático."
                              : "Antes del foco. Usa la imagen original del sensor."}
                          </p>
                        )}
                      </section>
                    );
                  })}
                  <div className="note">
                    <ScanLine />
                    Las vistas se centran en la pupila. El cálculo usa los FITS
                    completos.
                  </div>
                </div>
                <section className="card setup">
                  <h2>
                    <Telescope />
                    Instrumento
                  </h2>
                  <label>Perfil del telescopio</label>
                  <div className="flex gap-2">
                    <select
                      aria-label="Perfil"
                      value={selected}
                      onChange={(e) => {
                        invalidate();
                        setProfile(allProfiles[e.target.value]);
                      }}
                    >
                      <option value="" disabled>
                        Personalizado
                      </option>
                      {Object.keys(allProfiles).map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                    <button
                      title="Guardar como perfil"
                      className="outline"
                      disabled={!valid}
                      onClick={() => setSaving(!saving)}
                    >
                      <Save />
                    </button>
                  </div>
                  {saving && (
                    <div className="flex gap-2 mt-2">
                      <input
                        placeholder="Nombre nuevo"
                        value={saveName}
                        onChange={(e) => setSaveName(e.target.value)}
                      />
                      <button
                        className="outline"
                        disabled={
                          !saveName.trim() || saveName.trim() in allProfiles
                        }
                        onClick={saveProfile}
                      >
                        Guardar
                      </button>
                    </div>
                  )}
                  <div className="fields">
                    {fields.map(([key, title, unit]) => (
                      <label key={key}>
                        {title}
                        <span>
                          <input
                            aria-label={title}
                            type="number"
                            min="0"
                            step={key === "binning" ? 1 : "any"}
                            value={profile[key] || ""}
                            onChange={(e) => {
                              invalidate();
                              setProfile({
                                ...profile,
                                [key]: Number(e.target.value),
                              });
                            }}
                          />
                          {unit}
                        </span>
                      </label>
                    ))}
                  </div>
                  <div className="engine">
                    <Activity />
                    <div>
                      <b>Fourier iterativo</b>
                      <small>Extracción automática · 3 ciclos</small>
                    </div>
                  </div>
                  <button
                    className="primary w-full"
                    disabled={!ready || !valid}
                    onClick={() => compute("analyze")}
                  >
                    {busy === "analyze"
                      ? "Reconstruyendo…"
                      : "Reconstruir frente"}
                    <ArrowRight />
                  </button>
                </section>
              </div>
            </>
          ) : (
            r && (
              <>
                <div className="title">
                  <div>
                    <label>
                      {r.motor} · {r.wavelength_nm} nm
                    </label>
                    <h1>
                      {page === "results"
                        ? "Frente de onda"
                        : "Coeficientes de Zernike"}
                    </h1>
                  </div>
                  <button
                    className="primary"
                    onClick={() =>
                      request<{ folder: string }>("export", {}, (d) =>
                        setMessage("Exportado en " + d.folder),
                      )
                    }
                  >
                    <Download />
                    Exportar resultados
                  </button>
                </div>
                <div className="metrics">
                  {[
                    ["RMS", fmt(r.rms), "nm"],
                    ["Pico a valle", fmt(r.pv), "nm"],
                    ["Pico PSF / ideal", fmt(100 * r.peak), "%"],
                    ["Pupila", r.samples.toLocaleString("es-ES"), "px"],
                    ["Tiempo de cálculo", fmt(r.elapsed, 3), "s"],
                  ].map(([label, v, u]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{v}</strong> {u}
                    </div>
                  ))}
                </div>
                {page === "results" ? (
                  <>
                    <div className="figures">
                      <Figure
                        label="Camino óptico"
                        src={r.front}
                        caption={`${fmt(r.lo, 1)} a ${fmt(r.hi, 1)} nm`}
                      />
                      <Figure
                        label="Interferograma"
                        src={r.interferogram}
                        caption={`${r.fringes} franjas ${r.horizontal ? "horizontales" : "verticales"} · J = ${r.intensity}`}
                      />
                      <Figure
                        label={
                          ideal
                            ? "PSF ideal"
                            : r.wr_psf
                              ? "PSF · WinRoddier"
                              : "PSF · frente activo"
                        }
                        src={ideal ? r.ideal : r.psf}
                        caption={
                          r.wr_psf
                            ? ideal
                              ? "Lineal · mínimo a máximo"
                              : `Lineal · Z4 adicional: ${fmt(r.psf_z4_extra_nm)} nm`
                            : "−50 a 0 dB · respecto al ideal"
                        }
                      />
                    </div>
                    <div className="options">
                      <label>
                        Franjas
                        <input
                          key={r.fringes}
                          type="number"
                          min="0"
                          defaultValue={r.fringes}
                          onBlur={(e) => {
                            const v = Number(e.target.value);
                            if (v >= 0 && v !== r.fringes)
                              render({ fringes: v });
                            else e.target.value = String(r.fringes);
                          }}
                        />
                      </label>
                      <select
                        aria-label="Orientación"
                        value={Number(r.horizontal)}
                        onChange={(e) =>
                          render({ horizontal: e.target.value === "1" })
                        }
                      >
                        <option value={0}>Verticales</option>
                        <option value={1}>Horizontales</option>
                      </select>
                      <label>
                        Intensidad
                        <input
                          key={r.intensity}
                          min="0"
                          step="0.1"
                          type="number"
                          defaultValue={r.intensity}
                          onBlur={(e) => {
                            const v = Number(e.target.value);
                            if (v >= 0 && v !== r.intensity)
                              render({ intensity: v });
                            else e.target.value = String(r.intensity);
                          }}
                        />
                      </label>
                      {r.coeff_nm.length === 22 &&
                        Math.round(r.diameter_px / 2) <= 246 && (
                          <label
                            className="ml-auto"
                            title="WinRoddier suma una vez más el Z4 ajustado, aunque ya esté activo. No modifica el OPD ni el RMS."
                          >
                            <input
                              type="checkbox"
                              checked={r.wr_psf}
                              onChange={(e) =>
                                render({ wr_psf: e.target.checked })
                              }
                            />
                            PSF WinRoddier (+Z4)
                          </label>
                        )}
                      <label>
                        <input
                          type="checkbox"
                          checked={ideal}
                          onChange={(e) => setIdeal(e.target.checked)}
                        />
                        PSF ideal
                      </label>
                    </div>
                    <section className="card chart">
                      <button onClick={() => setPage("modes")}>
                        Modos activos · nm <ChevronRight />
                      </button>
                      {r.coeff_nm.length ? (
                        <div className="bars">
                          {r.coeff_nm.map((v, i) => (
                            <button
                              title={`${r.names[i]} · ${fmt(v, 4)} nm`}
                              key={i}
                              onClick={() => setPage("modes")}
                            >
                              <i
                                style={{
                                  height:
                                    (r.active[i]
                                      ? (Math.abs(v) / max) * 46
                                      : 0) + "%",
                                  bottom: v >= 0 ? "50%" : "auto",
                                  top: v < 0 ? "50%" : "auto",
                                  background:
                                    v < 0 ? "var(--negative)" : "var(--blue)",
                                }}
                              />
                              <small>Z{i + 1}</small>
                            </button>
                          ))}
                        </div>
                      ) : (
                        <p>OPD sin tabla de coeficientes.</p>
                      )}
                    </section>
                  </>
                ) : (
                  <>
                    <div className="options">
                      <button onClick={() => render({ active: initial })}>
                        <RotateCcw />
                        Restaurar
                      </button>
                      <button
                        onClick={() =>
                          render({ active: r.active.map(() => true) })
                        }
                      >
                        Todos
                      </button>
                      <button
                        onClick={() =>
                          render({ active: r.active.map(() => false) })
                        }
                      >
                        Ninguno
                      </button>
                      {!!r.coeff_nm.length && (
                        <button
                          className="outline ml-auto"
                          onClick={() =>
                            request<Reference>("compare", {}, setRef)
                          }
                        >
                          <FileChartColumn />
                          Comparar con WinRoddier
                        </button>
                      )}
                    </div>
                    {ref && (
                      <p>
                        Referencia: {ref.name} · Comprueba que sea la misma
                        observación. Δ = PyRoddier − WinRoddier.
                      </p>
                    )}
                    <table>
                      <thead>
                        <tr>
                          <th>Activo</th>
                          <th>Componente</th>
                          <th>Ondas</th>
                          <th>PyRoddier · nm</th>
                          {ref && (
                            <>
                              <th>WinRoddier · nm</th>
                              <th>Δ · nm</th>
                              <th>|Δ| · %</th>
                            </>
                          )}
                        </tr>
                      </thead>
                      <tbody>
                        {r.names.map((name, i) => {
                          const v = r.coeff_nm[i],
                            w = ref?.values[i];
                          return (
                            <tr key={name}>
                              <td>
                                <input
                                  aria-label={name}
                                  type="checkbox"
                                  checked={r.active[i]}
                                  onChange={() =>
                                    render({
                                      active: r.active.map((a, j) =>
                                        j === i ? !a : a,
                                      ),
                                    })
                                  }
                                />
                              </td>
                              <td>
                                {v != null ? `Z${i + 1} · ` : ""}
                                {name}
                              </td>
                              <td>
                                {v != null ? fmt(v / r.wavelength_nm, 5) : "—"}
                              </td>
                              <td>{v != null ? fmt(v, 7) : "—"}</td>
                              {ref && (
                                <>
                                  <td>{w != null ? fmt(w, 7) : "—"}</td>
                                  <td>
                                    {w != null ? (v - w).toPrecision(5) : "—"}
                                  </td>
                                  <td>
                                    {w
                                      ? Math.abs(
                                          (100 * (v - w)) / w,
                                        ).toPrecision(5)
                                      : "—"}
                                  </td>
                                </>
                              )}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </>
                )}
              </>
            )
          )}
        </fieldset>
      </main>
      {(error || message) && (
        <div className={"toast " + (error ? "error" : "")} role="status">
          {error || message}
          <button
            aria-label="Cerrar mensaje"
            onClick={() => {
              setMessage("");
              setError("");
            }}
          >
            <X />
          </button>
        </div>
      )}
      <footer>
        <span>
          {busy ? (
            <>
              <LoaderCircle className="animate-spin" />
              Procesando…
            </>
          ) : (
            <>
              <i className="on" />
              Local · {r?.extraction?.native ? "CPU nativa" : "PyRoddier 1.1"}
            </>
          )}
        </span>
        <About />
      </footer>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
