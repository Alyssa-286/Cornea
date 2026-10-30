import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Unit } from "../types";

interface Point { recorded_utc: string; temperature_c: number | null; source?: string }

const SERIES_COLORS = ["#38bdf8", "#2dd4bf", "#a78bfa", "#f472b6", "#facc15", "#fb923c"];
export const seriesColor = (i: number) => SERIES_COLORS[i % SERIES_COLORS.length];

/** Temperature history for one unit with its configured limits drawn as reference lines/bands. */
export function TempChart({ points, unit, height = 220, color = "#38bdf8" }: { points: Point[]; unit?: Pick<Unit, "lower_limit_c" | "upper_limit_c" | "warn_low_c" | "warn_high_c">; height?: number; color?: string }) {
  const data = points.filter((p) => p.temperature_c !== null).map((p) => ({ t: new Date(p.recorded_utc).getTime(), v: p.temperature_c }));
  if (!data.length) return <div className="chart-empty" style={{ height }}>No valid readings in this period</div>;
  const values = data.map((d) => d.v as number);
  const limits = [unit?.lower_limit_c, unit?.upper_limit_c].filter((x): x is number => x !== null && x !== undefined);
  const lo = Math.min(...values, ...limits) - 1;
  const hi = Math.max(...values, ...limits) + 1;
  return <div className="chart" style={{ height }}>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: -12 }}>
        <CartesianGrid stroke="rgba(148,163,184,0.15)" vertical={false} />
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tick={{ fill: "#94a3b8", fontSize: 11 }}
          tickFormatter={(t) => new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })} minTickGap={40} />
        <YAxis domain={[Math.floor(lo), Math.ceil(hi)]} tick={{ fill: "#94a3b8", fontSize: 11 }} unit="°" width={48} />
        {unit?.warn_high_c != null && unit?.upper_limit_c != null && <ReferenceArea y1={unit.warn_high_c} y2={unit.upper_limit_c} fill="#f59e0b" fillOpacity={0.08} />}
        {unit?.warn_low_c != null && unit?.lower_limit_c != null && <ReferenceArea y1={unit.lower_limit_c} y2={unit.warn_low_c} fill="#f59e0b" fillOpacity={0.08} />}
        {unit?.upper_limit_c != null && <ReferenceLine y={unit.upper_limit_c} stroke="#f87171" strokeDasharray="5 4" label={{ value: `upper ${unit.upper_limit_c}°`, fill: "#f87171", fontSize: 10, position: "insideTopRight" }} />}
        {unit?.lower_limit_c != null && <ReferenceLine y={unit.lower_limit_c} stroke="#f87171" strokeDasharray="5 4" label={{ value: `lower ${unit.lower_limit_c}°`, fill: "#f87171", fontSize: 10, position: "insideBottomRight" }} />}
        <Tooltip contentStyle={{ background: "#0f2342", border: "1px solid #1e3a5f", borderRadius: 8, color: "#e2e8f0" }}
          labelFormatter={(t) => new Date(Number(t)).toLocaleString()} formatter={(v) => [`${Number(v).toFixed(2)} °C`, "Temperature"]} />
        <Line type="monotone" dataKey="v" stroke={color} strokeWidth={2} dot={data.length < 40} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
