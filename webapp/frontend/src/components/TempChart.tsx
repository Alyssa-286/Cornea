import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Unit } from "../types";

interface Point { recorded_utc: string; temperature_c: number | null; source?: string }

/** Light-theme chart tokens (mirror the CSS variables in styles.css; recharts needs literal colours). */
export const CHART = {
  text: "#3a3c4e", muted: "#6c6f80", grid: "#e7e2d9", line2: "#d8d1c4",
  ok: "#0f9f6e", warn: "#c98a00", critical: "#d4264f", accent: "#5b4ce0", demo: "#9b4fd6",
};
export const chartTick = { fill: CHART.muted, fontSize: 11 };
export const chartAxisLine = { stroke: CHART.grid };
export const chartTooltipStyle = {
  background: "#ffffff", border: `1px solid ${CHART.grid}`, borderRadius: 12,
  boxShadow: "0 8px 24px rgba(28,29,41,.12)", color: CHART.text, padding: "8px 12px", fontSize: 12.5,
};
export const chartTooltipLabel = { color: CHART.muted, fontSize: 11.5, marginBottom: 2 };
export const chartCursor = { stroke: CHART.line2, strokeDasharray: "3 3" };

/** Series palette chosen for contrast on white; status colours are kept out so a line is never mistaken for an alarm. */
const SERIES_COLORS = ["#5b4ce0", "#0e8f8a", "#2b7fd6", "#c2418a", "#b06d12", "#5f6b7a"];
export const seriesColor = (i: number) => SERIES_COLORS[i % SERIES_COLORS.length];

/** Temperature history for one unit with its configured limits drawn as reference lines/bands. */
export function TempChart({ points, unit, height = 220, color = CHART.accent }: { points: Point[]; unit?: Pick<Unit, "lower_limit_c" | "upper_limit_c" | "warn_low_c" | "warn_high_c">; height?: number; color?: string }) {
  const data = points.filter((p) => p.temperature_c !== null).map((p) => ({ t: new Date(p.recorded_utc).getTime(), v: p.temperature_c }));
  if (!data.length) return <div className="chart-empty" style={{ height }}>No valid readings in this period</div>;
  const values = data.map((d) => d.v as number);
  const limits = [unit?.lower_limit_c, unit?.upper_limit_c].filter((x): x is number => x !== null && x !== undefined);
  const lo = Math.min(...values, ...limits) - 1;
  const hi = Math.max(...values, ...limits) + 1;
  return <div className="chart" style={{ height }}>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: -12 }}>
        <CartesianGrid stroke={CHART.grid} strokeDasharray="3 4" vertical={false} />
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tick={chartTick} axisLine={chartAxisLine} tickLine={false}
          tickFormatter={(t) => new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })} minTickGap={40} />
        <YAxis domain={[Math.floor(lo), Math.ceil(hi)]} tick={chartTick} axisLine={false} tickLine={false} unit="°" width={48} />
        {unit?.warn_high_c != null && unit?.upper_limit_c != null && <ReferenceArea y1={unit.warn_high_c} y2={unit.upper_limit_c} fill={CHART.warn} fillOpacity={0.1} />}
        {unit?.warn_low_c != null && unit?.lower_limit_c != null && <ReferenceArea y1={unit.lower_limit_c} y2={unit.warn_low_c} fill={CHART.warn} fillOpacity={0.1} />}
        {unit?.upper_limit_c != null && <ReferenceLine y={unit.upper_limit_c} stroke={CHART.critical} strokeDasharray="5 4" label={{ value: `upper ${unit.upper_limit_c}°`, fill: CHART.critical, fontSize: 10, position: "insideTopRight" }} />}
        {unit?.lower_limit_c != null && <ReferenceLine y={unit.lower_limit_c} stroke={CHART.critical} strokeDasharray="5 4" label={{ value: `lower ${unit.lower_limit_c}°`, fill: CHART.critical, fontSize: 10, position: "insideBottomRight" }} />}
        <Tooltip contentStyle={chartTooltipStyle} labelStyle={chartTooltipLabel} itemStyle={{ color: CHART.text }} cursor={chartCursor}
          labelFormatter={(t) => new Date(Number(t)).toLocaleString()} formatter={(v) => [`${Number(v).toFixed(2)} °C`, "Temperature"]} />
        <Line type="monotone" dataKey="v" stroke={color} strokeWidth={2.25} dot={data.length < 40 ? { r: 2.5, fill: color, strokeWidth: 0 } : false}
          activeDot={{ r: 4.5, fill: "#ffffff", stroke: color, strokeWidth: 2 }} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
