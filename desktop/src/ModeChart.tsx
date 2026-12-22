import { ChevronRight } from "lucide-react";

// Translate the engine labels, never infer a term from its position in a filtered list.
const names: Record<string, string> = {
  Piston: "Pistón",
  "Tilt X": "Inclinación X",
  "Tilt Y": "Inclinación Y",
  Defocus: "Desenfoque",
  "Astigmatism 0°": "Astigmatismo 0°",
  "Astigmatism 45°": "Astigmatismo 45°",
  "Trefoil X": "Trébol X",
  "Trefoil Y": "Trébol Y",
  Spherical: "Esférica",
  "2nd Astig 0°": "Astigmatismo 2.º · 0°",
  "2nd Astig 45°": "Astigmatismo 2.º · 45°",
  "Tetrafoil 0°": "Cuadrifolio 0°",
  "Tetrafoil 22.5°": "Cuadrifolio 22,5°",
  "2nd Coma X": "Coma secundaria X",
  "2nd Coma Y": "Coma secundaria Y",
  "2nd Trefoil X": "Trébol secundario X",
  "2nd Trefoil Y": "Trébol secundario Y",
  "Pentafoil X": "Pentafolio X",
  "Pentafoil Y": "Pentafolio Y",
  "2nd Spherical": "Esférica secundaria",
};

export const modeName = (name: string) => names[name] ?? name;

const decimal = new Intl.NumberFormat("es-ES", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  useGrouping: false,
});

function formatted(value: number, withSign = true) {
  const magnitude = Math.abs(value);
  const sign = value < 0 ? "−" : value > 0 ? "+" : "";
  // Avoid reporting a nonzero fit as ±0.00 or overflowing the value column.
  const text =
    magnitude >= 10000 || (magnitude > 0 && magnitude < 0.005)
      ? magnitude.toExponential(2).replace(".", ",")
      : decimal.format(magnitude);
  return withSign ? sign + text : text;
}

type Props = {
  result: { names: string[]; active: boolean[]; coeff_nm: number[] };
  showExcluded: boolean;
  setShowExcluded: (show: boolean) => void;
  openModes: (index?: number) => void;
};

export function ModeChart({
  result,
  openModes,
  showExcluded,
  setShowExcluded,
}: Props) {
  // The residual has a checkbox but is not a fitted coefficient.
  const modes = result.coeff_nm.map((value, index) => ({
    index,
    value,
    active: result.active[index],
    name: modeName(result.names[index]),
  }));
  if (!modes.length) return <p>OPD sin tabla de coeficientes.</p>;
  const active = modes.filter((mode) => mode.active);
  const peak = Math.max(0, ...active.map(({ value }) => Math.abs(value)));
  const visible = showExcluded ? modes : active;
  const half = Math.ceil(visible.length / 2);

  return (
    <section
      className="card mode-chart"
      data-dense={visible.length > 16}
      aria-label="Coeficientes de Zernike en nanómetros"
    >
      <div className="mode-toolbar">
        <h2>
          Coeficientes de Zernike
          {peak > 0 && <span>Escala ±{formatted(peak, false)} nm</span>}
        </h2>
        <div
          className="mode-filter"
          role="group"
          aria-label="Mostrar coeficientes"
        >
          <button
            aria-pressed={!showExcluded}
            onClick={() => setShowExcluded(false)}
          >
            Activos ({active.length})
          </button>
          <button
            aria-pressed={showExcluded}
            onClick={() => setShowExcluded(true)}
          >
            Todos ({modes.length})
          </button>
        </div>
        <button className="edit-modes" onClick={() => openModes()}>
          Editar modos <ChevronRight />
        </button>
      </div>
      {!visible.length ? (
        <p>
          No hay coeficientes activos. Elige «Todos» para ver los valores del
          ajuste.
        </p>
      ) : (
        <div className="mode-columns">
          {[visible.slice(0, half), visible.slice(half)].map(
            (group, column) =>
              group.length > 0 && (
                <div key={column} className="mode-column">
                  <div className="mode-axis" aria-hidden="true">
                    <span>Modo</span>
                    <span className="mode-scale">
                      <span>−</span>0<span>+</span>
                    </span>
                    <span>Valor (nm)</span>
                  </div>
                  {group.map(({ index, name, value, active }) => (
                    <button
                      key={index}
                      className="mode-row"
                      data-active={active}
                      aria-label={`Z${index + 1} · ${name}, ${formatted(value)} nm, ${active ? "activo" : "excluido"}. Ver detalle`}
                      onClick={() => openModes(index)}
                    >
                      <span className="mode-id">Z{index + 1}</span>
                      <span>{name}</span>
                      {active ? (
                        <span className="mode-track" aria-hidden="true">
                          <span
                            className={value < 0 ? "minus" : "plus"}
                            style={{
                              width: `${peak ? (50 * Math.abs(value)) / peak : 0}%`,
                            }}
                          />
                        </span>
                      ) : (
                        <span className="mode-excluded">Excluido</span>
                      )}
                      <span className="mode-value">{formatted(value)}</span>
                    </button>
                  ))}
                </div>
              ),
          )}
        </div>
      )}
    </section>
  );
}
