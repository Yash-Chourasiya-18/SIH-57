import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Waves,
  Layers,
  FlaskConical,
  Info,
  ChevronDown,
  ChevronUp,
  Crosshair,
  Radar,
  BarChart2,
  ShieldAlert,
} from 'lucide-react';
import { Detection } from '../types';

// ─── Object-specific acoustic characteristic bullet points ──────────────────
// These are human-readable descriptions of what each scenario's
// acoustic signature looks like in the detection result.
// They are looked up by object_type from the backend response —
// the frontend never independently decides what was detected.
//
// Prototype simulation data — intended to be replaced by a trained
// sonar detection model in production.
const ACOUSTIC_CHARACTERISTICS: Record<string, string[]> = {
  'Fishing Net': [
    'Elongated high-contrast structure across backscatter swath',
    'Measurable acoustic shadow consistent with extended debris',
    'Irregular high-entropy texture response',
    'High known-class similarity to configured net scenario',
  ],
  'Metal Debris': [
    'Strong localised specular backscatter response',
    'Compact structural footprint with hard acoustic boundary',
    'Pronounced crisp-edged acoustic shadow',
    'High known-class similarity to metallic obstruction scenario',
  ],
  'Plastic Debris': [
    'Moderate diffuse backscatter response',
    'Irregular porous texture distribution',
    'Weaker, less-defined acoustic shadow',
    'Moderate similarity to synthetic polymer scenario',
  ],
  'Ship Debris': [
    'High-contrast linear structural boundaries',
    'Extensive proportional acoustic shadow',
    'Dense high-amplitude structural backscatter profile',
    'Very high known-class similarity to hull fragment scenario',
  ],
  'Rock / Natural Object': [
    'Stable seabed-compatible texture variation',
    'Relatively consistent backscatter level',
    'Natural-looking gradual spatial structure',
    'High known-class similarity to geological feature scenario',
  ],
  'Unknown Anomaly': [
    'Unusual acoustic response not matching known scenarios',
    'Low known-class similarity to all configured categories',
    'Elevated out-of-distribution (OOD) anomaly score',
    'Manual visual verification strongly recommended',
  ],
};

// ─── Risk factor display names ───────────────────────────────────────────────
const FACTOR_LABELS: Record<string, string> = {
  object_hazard:        'Object Classification Hazard',
  physical_dimensions:  'Physical Dimensions & Span',
  depth_vulnerability:  'Depth Vulnerability',
  acoustic_signature:   'Acoustic Backscatter & Shadow',
  ood_uncertainty:      'Out-of-Distribution Uncertainty',
};

// ─── Helpers ────────────────────────────────────────────────────────────────
/** Clamp a value to [min, max]. */
function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v));
}

/** Convert backscatter dB (typically -30 to 0) to 0–100 % for the bar. */
function backscatterPct(db: number): number {
  return clamp(((db + 30) / 30) * 100, 0, 100);
}

interface MeterCardProps {
  label: string;
  value: string;
  pct: number;      // 0–100, controls bar fill width
  barColor: string; // Tailwind gradient class
  sub?: string;     // optional small sub-label
}

/** A compact card with a label, value, and a filled progress bar. */
function MeterCard({ label, value, pct, barColor, sub }: MeterCardProps) {
  return (
    <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-2">
      <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
        <span className="uppercase tracking-wider">{label}</span>
        {sub && <span className="text-slate-500">{sub}</span>}
      </div>
      <div className="text-base font-bold font-mono text-white">{value}</div>
      <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${barColor} transition-all duration-500`}
          style={{ width: `${clamp(pct, 0, 100)}%` }}
        />
      </div>
    </div>
  );
}

// ─── Component ───────────────────────────────────────────────────────────────

interface AcousticEvidencePanelProps {
  detection: Detection;
}

/**
 * AcousticEvidencePanel
 *
 * Renders the "Acoustic Evidence" section for a detection result.
 * All values come from the backend API response — no independent
 * measurements are calculated here.
 *
 * Prototype simulation data — intended to be replaced by a trained
 * sonar detection model in production.
 */
export const AcousticEvidencePanel: React.FC<AcousticEvidencePanelProps> = ({
  detection,
}) => {
  const [showFactors, setShowFactors] = useState(true);

  // ── Derived display values ─────────────────────────────────────────────────
  const backscatterDb  = detection.backscatter_intensity_db ?? null;
  const entropy        = detection.entropy_score ?? null;
  const shadowM        = detection.acoustic_shadow_len_m ?? null;   // null when YOLO active
  const knownSim       = detection.known_similarity;   // 0–1
  const oodScore       = detection.ood_score;           // 0–1
  const confidence     = detection.confidence;          // 0–1

  // Anomaly warning trigger: is_anomaly flag OR high OOD score
  const isAnomaly      = detection.is_anomaly || oodScore > 0.6;

  // Object-specific characteristics (looked up by backend-provided object_type)
  const characteristics: string[] =
    ACOUSTIC_CHARACTERISTICS[detection.object_type] ??
    ACOUSTIC_CHARACTERISTICS['Unknown Anomaly'];

  // Acoustic profile sentence from metadata (set by the backend scenario engine)
  const acousticProfile: string =
    (detection.metadata as any)?.acoustic_profile ??
    `Standard side-scan backscatter profile observed for ${detection.object_type}.`;

  // Risk factors from backend
  const fb = detection.factor_breakdown;
  const factorEntries = fb
    ? Object.entries(fb).map(([key, score]) => ({
        key,
        label: FACTOR_LABELS[key] ?? key,
        score: score as number,
      }))
    : [];
  const maxFactor = 30; // maximum any single factor can contribute

  return (
    <div className="space-y-5">

      {/* ── Section Header ────────────────────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Waves className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-bold text-slate-100 font-mono uppercase tracking-wider">
            Acoustic Evidence
          </h2>
          <span className="px-2 py-0.5 rounded text-[9px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
            SONAR SIGNAL ANALYSIS
          </span>
        </div>
        {/* Prototype indicator */}
        <div className="flex items-center gap-1.5 text-[10px] font-mono text-amber-400/70">
          <FlaskConical className="w-3 h-3" />
          <span>Prototype Acoustic Analysis</span>
          <div className="relative group">
            <Info className="w-3 h-3 text-slate-500 cursor-help" />
            <div className="absolute right-0 top-5 z-10 w-64 p-2.5 rounded-xl bg-slate-900 border border-slate-700 text-[10px] text-slate-300 font-sans leading-relaxed opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none shadow-xl">
              Values shown here are deterministic prototype scenario data.
              The production system will replace these with measurements from
              a trained sonar analysis model.
            </div>
          </div>
        </div>
      </div>

      {/* ── Section A — Acoustic Metric Meter Cards ───────────────────────── */}
      <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 space-y-4">

        <div className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center gap-2">
          <Activity className="w-3.5 h-3.5 text-cyan-400" />
          ACOUSTIC SIGNAL METRICS
        </div>

        {/* Row 1: 4 primary meters */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {backscatterDb !== null && (
            <MeterCard
              label="Backscatter"
              value={`${backscatterDb.toFixed(1)} dB`}
              pct={backscatterPct(backscatterDb)}
              barColor="from-cyan-600 to-cyan-400"
              sub="−30 to 0 dB"
            />
          )}
          {entropy !== null && (
            <MeterCard
              label="Entropy Score"
              value={entropy.toFixed(2)}
              pct={entropy * 100}
              barColor="from-blue-600 to-blue-400"
              sub="0.0 → 1.0"
            />
          )}
          {shadowM !== null ? (
            <MeterCard
              label="Acoustic Shadow"
              value={`${shadowM.toFixed(1)} m`}
              pct={clamp((shadowM / 20) * 100, 0, 100)}
              barColor="from-violet-600 to-violet-400"
              sub="0 → 20 m"
            />
          ) : (
            <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-2">
              <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                <span className="uppercase tracking-wider">Acoustic Shadow</span>
                <span className="text-slate-500">0 → 20 m</span>
              </div>
              <div className="text-base font-bold font-mono text-slate-500">N/A</div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full" />
            </div>
          )}
          <MeterCard
            label="Known Similarity"
            value={`${Math.round(knownSim * 100)}%`}
            pct={knownSim * 100}
            barColor="from-emerald-600 to-emerald-400"
            sub="0 → 100%"
          />
        </div>

        {/* Row 2: OOD + Confidence */}
        <div className="grid grid-cols-2 gap-3">
          {/* OOD — inverted: high OOD is bad, so bar colour shifts */}
          <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
              <span className="uppercase tracking-wider">OOD Score</span>
              <span className={`font-bold text-[10px] ${
                oodScore > 0.6
                  ? 'text-amber-400'
                  : oodScore > 0.3
                    ? 'text-yellow-400'
                    : 'text-emerald-400'
              }`}>
                {oodScore > 0.6 ? 'HIGH' : oodScore > 0.3 ? 'MOD' : 'LOW'}
              </span>
            </div>
            <div className="text-base font-bold font-mono text-white">
              {Math.round(oodScore * 100)}%
            </div>
            <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-500 bg-gradient-to-r ${
                  oodScore > 0.6
                    ? 'from-amber-600 to-amber-400'
                    : oodScore > 0.3
                      ? 'from-yellow-600 to-yellow-400'
                      : 'from-emerald-600 to-emerald-400'
                }`}
                style={{ width: `${oodScore * 100}%` }}
              />
            </div>
          </div>

          {/* Detection Confidence */}
          <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
              <span className="uppercase tracking-wider">Detection Confidence</span>
              <span className="text-slate-500">prototype</span>
            </div>
            <div className="text-base font-bold font-mono text-cyan-400">
              {Math.round(confidence * 100)}%
            </div>
            <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-600 to-cyan-300 transition-all duration-500"
                style={{ width: `${confidence * 100}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* ── Section C — OOD / Anomaly Warning (conditional) ──────────────── */}
      {isAnomaly && (
        <div className="glass-panel p-5 rounded-2xl border border-amber-500/40 bg-amber-950/20 space-y-3">
          <div className="flex items-center gap-2 text-amber-400 font-mono text-xs font-bold">
            <AlertTriangle className="w-4 h-4" />
            ANOMALY STATUS — UNCLASSIFIED ACOUSTIC SIGNATURE
          </div>
          <p className="text-xs text-amber-200/80 leading-relaxed">
            The observed acoustic characteristics do not closely match the currently
            configured prototype object scenarios. The out-of-distribution score of{' '}
            <span className="font-bold text-amber-300">{Math.round(oodScore * 100)}%</span> and
            known-class similarity of{' '}
            <span className="font-bold text-amber-300">{Math.round(knownSim * 100)}%</span> indicate
            that this signature falls outside the expected range for all configured debris classes.
          </p>
          <p className="text-xs text-amber-300/70 font-mono">
            Manual marine inspection or ROV camera survey is strongly recommended before
            any operational intervention. Do NOT assume a hazard classification until
            ground-truth verification is complete.
          </p>
        </div>
      )}

      {/* ── Section B — Acoustic Interpretation ──────────────────────────── */}
      <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 space-y-4">

        <div className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center gap-2">
          <Radar className="w-3.5 h-3.5 text-cyan-400" />
          ACOUSTIC INTERPRETATION
        </div>

        {/* Profile sentence from backend metadata */}
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-200 leading-relaxed">
          <span className="text-slate-400 font-mono text-[10px] block mb-1">ACOUSTIC PROFILE (from scenario engine)</span>
          {acousticProfile}{' '}
          <span className="text-slate-400">
            The observed characteristics are consistent with the prototype scenario
            configured for{' '}
            <span className="text-cyan-300 font-semibold">{detection.object_type}</span> detection.
          </span>
        </div>

        {/* Object-specific bullet list */}
        <div className="space-y-2">
          <span className="block text-[10px] font-mono text-slate-400 uppercase tracking-wider">
            OBSERVED CHARACTERISTICS (scenario-based)
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {characteristics.map((c, i) => (
              <div
                key={i}
                className="flex items-start gap-2 p-2.5 rounded-xl bg-slate-900/60 border border-slate-800 text-[11px] text-slate-300"
              >
                <Crosshair className="w-3 h-3 text-cyan-400 shrink-0 mt-0.5" />
                <span>{c}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* ── Section D — Risk Factor Connection ──────────────────────────────
          Uses factor_breakdown directly from the API. No second risk calc.
      ─────────────────────────────────────────────────────────────────────── */}
      {factorEntries.length > 0 && (
        <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 space-y-3">
          <button
            className="w-full flex items-center justify-between text-[10px] font-mono text-slate-400 uppercase tracking-wider"
            onClick={() => setShowFactors(v => !v)}
          >
            <span className="flex items-center gap-2">
              <BarChart2 className="w-3.5 h-3.5 text-cyan-400" />
              RISK FACTOR BREAKDOWN (from backend engine)
            </span>
            {showFactors
              ? <ChevronUp className="w-3.5 h-3.5" />
              : <ChevronDown className="w-3.5 h-3.5" />
            }
          </button>

          {showFactors && (
            <div className="space-y-2.5 pt-1">
              {factorEntries.map(({ key, label, score }) => (
                <div key={key} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-slate-300">{label}</span>
                    <span className="text-cyan-400 font-bold">{score} pts</span>
                  </div>
                  <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-600 to-cyan-400 transition-all duration-500"
                      style={{ width: `${clamp((score / maxFactor) * 100, 0, 100)}%` }}
                    />
                  </div>
                </div>
              ))}

              <div className="pt-1 flex items-center gap-1.5 text-[10px] font-mono text-slate-500">
                <ShieldAlert className="w-3 h-3 text-cyan-400/50" />
                Total risk score: {detection.risk_score}/100 ({detection.risk_level})
                — calculated by backend risk engine, not the frontend.
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Section E — Prototype Disclosure ─────────────────────────────── */}
      <div className="flex items-start gap-2 px-4 py-3 rounded-xl bg-slate-900/40 border border-slate-800/60 text-[10px] font-mono text-slate-500 leading-relaxed">
        <FlaskConical className="w-3.5 h-3.5 text-amber-500/50 shrink-0 mt-0.5" />
        <span>
          <span className="text-amber-400/70 font-bold">Prototype Acoustic Analysis</span>
          {' — '}
          Values shown here are deterministic prototype scenario data produced by the
          scenario simulation engine. The production system will replace these with
          real acoustic measurements and outputs from a trained sonar detection model.
        </span>
      </div>

    </div>
  );
};
