import React, { useState, useEffect } from 'react';
import { 
  FileText, 
  Download, 
  Printer, 
  ShieldCheck, 
  Anchor, 
  Compass, 
  Calendar, 
  CheckCircle2, 
  Sparkles, 
  AlertTriangle,
  Send,
  Building,
  ArrowLeft,
  RefreshCw,
  UserCheck,
  XCircle,
  HelpCircle,
  Clock,
  Layers,
  Activity,
  Crosshair,
  BarChart2,
  ShieldAlert,
  Info
} from 'lucide-react';
import { Detection } from '../types';
import { getDeterministicCoordinates } from '../utils/geolocation';

interface ReportGenerationPageProps {
  currentDetection?: Detection | null;
  allDetections?: Detection[];
  setActiveTab: (tab: string) => void;
}

const FACTOR_LABELS: Record<string, string> = {
  object_hazard:        'Object Classification Hazard',
  physical_dimensions:  'Physical Dimensions & Span',
  depth_vulnerability:  'Depth Vulnerability',
  acoustic_signature:   'Acoustic Backscatter & Shadow',
  ood_uncertainty:      'Out-of-Distribution Uncertainty',
};

export const ReportGenerationPage: React.FC<ReportGenerationPageProps> = ({ 
  currentDetection, 
  allDetections,
  setActiveTab 
}) => {
  // No default fallback — only show verified backend detections.
  // If page is opened without running analysis, activeDet will be null and we
  // render an empty state directing the user to the analysis page.
  const activeDet = currentDetection || null;
  const [generatedTime, setGeneratedTime] = useState<string>(() => new Date().toUTCString());
  const [surveyor] = useState<string>('Dr. Aris Thorne');
  const [organization] = useState<string>('National Marine & Defense Intelligence Bureau');
  const [isCompiling, setIsCompiling] = useState<boolean>(false);

  // ─── Human Verification State from Task #5 (localStorage) ─────────────────
  const storageKey = `marineeye_verification_${activeDet?.detection_code || activeDet?.id || 'none'}`;
  const [verificationData, setVerificationData] = useState<{
    status: string | null;
    note: string;
    updated_at: string | null;
  }>({ status: null, note: '', updated_at: null });

  useEffect(() => {
    try {
      const stored = localStorage.getItem(storageKey);
      if (stored) {
        const parsed = JSON.parse(stored);
        setVerificationData({
          status: parsed.status || null,
          note: parsed.note || '',
          updated_at: parsed.updated_at || null
        });
      } else {
        setVerificationData({ status: null, note: '', updated_at: null });
      }
    } catch {
      setVerificationData({ status: null, note: '', updated_at: null });
    }
  }, [storageKey, activeDet?.detection_code, activeDet?.id]);

  // Show empty state if no detection is available
  if (!activeDet) {
    return (
      <div className="w-full max-w-[1750px] mx-auto px-4 sm:px-6 lg:px-8 xl:px-12 py-8">
        <div className="flex flex-col items-center justify-center min-h-[60vh] gap-6">
          <div className="p-6 rounded-3xl bg-slate-900/80 border border-slate-700 flex flex-col items-center gap-4 text-center max-w-md">
            <div className="p-4 rounded-2xl bg-slate-800 border border-slate-700">
              <FileText className="w-10 h-10 text-slate-500" />
            </div>
            <div>
              <div className="text-xs font-mono text-slate-400 uppercase tracking-widest mb-1">REPORT GENERATION</div>
              <h2 className="text-xl font-black text-white font-mono uppercase tracking-wider">NO DETECTION DATA</h2>
              <p className="text-xs text-slate-400 mt-2 leading-relaxed">
                No detection result is available to generate a report. Please run a sonar scan analysis first.
              </p>
            </div>
            <button
              onClick={() => setActiveTab('analyze')}
              className="px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/40 text-cyan-300 text-xs font-mono font-bold transition-all"
            >
              Go to Sonar Analysis
            </button>
          </div>
        </div>
      </div>
    );
  }

  // ─── Survey Area: Check if present in detection metadata, fallback to Survey Area
  const surveyArea = (activeDet as any)?.survey_area ||
    (activeDet.metadata as any)?.survey_area ||
    'Survey Area N/A';

  // ─── Sonar Evidence: Strictly from backend response, NO hardcoded fallbacks
  const backscatterDisplay = activeDet.backscatter_intensity_db !== undefined && activeDet.backscatter_intensity_db !== null
    ? `${activeDet.backscatter_intensity_db.toFixed(1)} dB`
    : 'N/A';
  const entropyDisplay = activeDet.entropy_score !== undefined && activeDet.entropy_score !== null
    ? activeDet.entropy_score.toFixed(2)
    : 'N/A';
  const shadowDisplay = activeDet.acoustic_shadow_len_m !== undefined && activeDet.acoustic_shadow_len_m !== null
    ? `${activeDet.acoustic_shadow_len_m.toFixed(1)} m`
    : 'N/A';
  const knownSimDisplay = activeDet.known_similarity !== undefined && activeDet.known_similarity !== null
    ? `${Math.round(activeDet.known_similarity * 100)}%`
    : 'N/A';
  const oodScoreDisplay = activeDet.ood_score !== undefined && activeDet.ood_score !== null
    ? `${Math.round(activeDet.ood_score * 100)}%`
    : 'N/A';
  const anomalyDisplay = activeDet.is_anomaly !== undefined
    ? (activeDet.is_anomaly ? 'ANOMALOUS / OOD SIGNATURE' : 'NOMINAL IN-DISTRIBUTION')
    : 'N/A';
  const acousticProfile = (activeDet.metadata as any)?.acoustic_profile || 'Not Available';

  // ─── Geographic coordinates: ONLY verified backend values, no deterministic fallback
  const latDisplay = activeDet.latitude != null ? `${activeDet.latitude.toFixed(5)}° N` : 'UNAVAILABLE';
  const lonDisplay = activeDet.longitude != null ? `${activeDet.longitude.toFixed(5)}° E` : 'UNAVAILABLE';
  const latCsvDisplay = activeDet.latitude != null ? activeDet.latitude.toFixed(5) : 'UNAVAILABLE';
  const lonCsvDisplay = activeDet.longitude != null ? activeDet.longitude.toFixed(5) : 'UNAVAILABLE';

  // Handle re-compiling report
  const handleGenerateReport = () => {
    setIsCompiling(true);
    setTimeout(() => {
      setGeneratedTime(new Date().toUTCString());
      setIsCompiling(false);
    }, 400);
  };

  const handlePrint = () => {
    window.print();
  };

  const handleDownloadCSV = () => {
    const headers = [
      "Report Ref",
      "Detection Code",
      "Object Type",
      "Confidence",
      "Risk Level",
      "Risk Score",
      "Depth (m)",
      "Latitude",
      "Longitude",
      "Survey Area",
      "Backscatter",
      "Entropy",
      "Shadow Length",
      "OOD Score",
      "Human Verification Status",
      "Human Verification Note",
      "Generated At"
    ];
    const rows = [[
      `REP-${activeDet.detection_code}`,
      activeDet.detection_code,
      `"${activeDet.object_type}"`,
      activeDet.confidence,
      activeDet.risk_level,
      activeDet.risk_score,
      activeDet.estimated_depth,
      latCsvDisplay,
      lonCsvDisplay,
      `"${surveyArea}"`,
      `"${backscatterDisplay}"`,
      `"${entropyDisplay}"`,
      `"${shadowDisplay}"`,
      `"${oodScoreDisplay}"`,
      `"${verificationData.status || 'PENDING OPERATOR REVIEW'}"`,
      `"${verificationData.note.replace(/"/g, '""')}"`,
      `"${generatedTime}"`
    ]];

    const csvContent = "data:text/csv;charset=utf-8," + [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `MarineEye_Report_${activeDet.detection_code}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Normalized Bounding Box Pct matching SonarCanvas
  const bboxLeft = activeDet.bbox ? `${activeDet.bbox.x * 100}%` : '0%';
  const bboxTop = activeDet.bbox ? `${activeDet.bbox.y * 100}%` : '0%';
  const bboxWidth = activeDet.bbox ? `${activeDet.bbox.w * 100}%` : '0%';
  const bboxHeight = activeDet.bbox ? `${activeDet.bbox.h * 100}%` : '0%';

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8 print:max-w-none print:p-0 print:space-y-0">
      
      {/* Top Header & Actions Bar (Hidden on print) */}
      <div className="no-print flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setActiveTab('results')}
              className="text-xs font-mono text-cyan-400 hover:text-cyan-300 flex items-center gap-1 transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Back to Detection Dossier</span>
            </button>
            <span className="text-slate-600 font-mono">•</span>
            <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
              OFFICIAL HYDROGRAPHIC DISPATCH
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white font-sans mt-1">
            Marine Survey & Sonar Detection Report
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={handleGenerateReport}
            disabled={isCompiling}
            className="px-4 py-2 rounded-xl bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/40 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isCompiling ? 'animate-spin' : ''}`} />
            <span>Generate Detection Report</span>
          </button>
          <button
            onClick={handleDownloadCSV}
            className="px-4 py-2 rounded-xl bg-slate-900 border border-cyan-500/30 hover:border-cyan-400 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export CSV</span>
          </button>
          <button
            onClick={handlePrint}
            className="px-5 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs font-mono flex items-center gap-2 shadow-lg shadow-cyan-500/25 transition-all"
          >
            <Printer className="w-4 h-4" />
            <span>Print / Save as PDF</span>
          </button>
        </div>
      </div>

      {/* Official Survey Document Card (Printable) */}
      <div className="glass-panel print-clean p-8 sm:p-12 rounded-3xl border border-cyan-500/30 bg-ocean-950 text-slate-100 shadow-2xl space-y-8 print:p-0 print:mt-0 print:border-none print:rounded-none print:shadow-none print:bg-white print:text-black print:space-y-5">
        
        {/* ─── 1. REPORT HEADER ──────────────────────────────────────────────── */}
        <div className="page-break-avoid flex flex-col sm:flex-row sm:items-start justify-between gap-6 pb-6 border-b-2 border-cyan-500/30 print:border-black print:pb-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <Anchor className="w-7 h-7 text-cyan-400 print:text-black" />
              <span className="font-mono font-black text-2xl tracking-wider text-white print:text-black">
                MarineEye<span className="text-cyan-400 print:text-black">.AI</span>
              </span>
            </div>
            <div className="text-xs text-slate-300 print:text-slate-700 font-mono font-semibold">
              Autonomous Marine Intelligence Platform
            </div>
            <div className="text-[11px] text-cyan-400 print:text-slate-800 font-mono">
              Hydrographic Side-Scan Sonar Marine Debris & Anomaly Detection Report
            </div>
          </div>

          <div className="text-left sm:text-right space-y-1 font-mono text-xs">
            <div className="text-cyan-400 print:text-black font-bold text-sm">
              REPORT REF: REP-{activeDet.detection_code}
            </div>
            <div className="text-slate-400 print:text-slate-600 text-[11px]">
              DATE / TIME: {generatedTime}
            </div>
            <div className="inline-block px-2.5 py-0.5 rounded text-[10px] font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/40 print:bg-slate-200 print:text-black">
              SURVEYOR: {surveyor} ({organization})
            </div>
          </div>
        </div>

        {/* ─── 2. DETECTION SUMMARY ─────────────────────────────────────────── */}
        <div className="page-break-avoid space-y-3">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
            <Crosshair className="w-4 h-4 text-cyan-400 print:text-black" />
            1. DETECTION SUMMARY
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 p-4 rounded-2xl bg-slate-900/80 border border-slate-800 font-mono text-xs print:bg-slate-100 print:text-black print:border-slate-300">
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Detection ID</span>
              <span className="font-bold text-cyan-300 print:text-black">{activeDet.detection_code}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Object Type</span>
              <span className="font-bold text-white print:text-black">{activeDet.object_type}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">AI Confidence</span>
              <span className="font-bold text-cyan-400 print:text-black">{Math.round(activeDet.confidence * 100)}% ({activeDet.confidence.toFixed(2)})</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Risk Level</span>
              <span className={`font-bold ${
                activeDet.risk_level === 'CRITICAL' ? 'text-red-400' :
                activeDet.risk_level === 'HIGH' ? 'text-orange-400' :
                activeDet.risk_level === 'MEDIUM' ? 'text-amber-300' :
                'text-emerald-400'
              } print:text-black`}>
                {activeDet.risk_level}
              </span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Risk Score</span>
              <span className="font-bold text-white print:text-black">{activeDet.risk_score} / 100</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Estimated Depth</span>
              <span className="font-bold text-slate-200 print:text-black">{activeDet.estimated_depth.toFixed(1)} m</span>
            </div>
          </div>
        </div>

        {/* ─── 3. SONAR ACOUSTIC EVIDENCE ────────────────────────────────────── */}
        <div className="page-break-avoid space-y-3">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400 print:text-black" />
            2. SONAR ACOUSTIC EVIDENCE & SIGNAL TELEMETRY
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 p-4 rounded-2xl bg-slate-900/80 border border-slate-800 font-mono text-xs print:bg-slate-100 print:text-black print:border-slate-300">
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Backscatter Intensity</span>
              <span className="font-bold text-cyan-300 print:text-black">{backscatterDisplay}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Entropy Score</span>
              <span className="font-bold text-blue-300 print:text-black">{entropyDisplay}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Acoustic Shadow</span>
              <span className="font-bold text-violet-300 print:text-black">{shadowDisplay}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Known Similarity</span>
              <span className="font-bold text-emerald-300 print:text-black">{knownSimDisplay}</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">OOD Score</span>
              <span className={`font-bold ${activeDet.ood_score > 0.6 ? 'text-amber-400' : 'text-slate-300'} print:text-black`}>
                {oodScoreDisplay}
              </span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Anomaly Status</span>
              <span className={`font-bold text-[10px] ${activeDet.is_anomaly ? 'text-fuchsia-400' : 'text-emerald-400'} print:text-black`}>
                {anomalyDisplay}
              </span>
            </div>
          </div>

          {/* Acoustic Profile / Interpretation Sentence */}
          <div className="p-3.5 rounded-xl bg-slate-900/50 border border-slate-800/80 text-xs text-slate-300 print:bg-transparent print:text-black print:border-none leading-relaxed">
            <span className="text-slate-400 print:text-slate-600 font-mono text-[10px] block mb-0.5">ACOUSTIC PROFILE INTERPRETATION:</span>
            {acousticProfile}
          </div>
        </div>

        {/* ─── 4. LOCATION & GEOSPATIAL FIX ─────────────────────────────────── */}
        <div className="page-break-avoid space-y-3">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
            <Compass className="w-4 h-4 text-cyan-400 print:text-black" />
            3. GEOSPATIAL LOCATION & BATHYMETRIC FIX
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 p-4 rounded-2xl bg-slate-900/80 border border-slate-800 font-mono text-xs print:bg-slate-100 print:text-black print:border-slate-300">
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">WGS-84 Latitude</span>
              <span className={`font-bold print:text-black ${activeDet.latitude != null ? 'text-cyan-300' : 'text-slate-500 italic text-[10px]'}`}>
                {latDisplay}
              </span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">WGS-84 Longitude</span>
              <span className={`font-bold print:text-black ${activeDet.longitude != null ? 'text-cyan-300' : 'text-slate-500 italic text-[10px]'}`}>
                {lonDisplay}
              </span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Estimated Depth</span>
              <span className="font-bold text-slate-200 print:text-black">{activeDet.estimated_depth.toFixed(1)} m</span>
            </div>
            <div>
              <span className="text-slate-400 print:text-slate-500 block text-[10px] uppercase">Survey Area</span>
              <span className="font-bold text-slate-200 print:text-black">{surveyArea}</span>
            </div>
          </div>
        </div>

        {/* ─── 5. HUMAN VERIFICATION (TASK #5) ──────────────────────────────── */}
        <div className="page-break-avoid space-y-3">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
            <UserCheck className="w-4 h-4 text-cyan-400 print:text-black" />
            4. HUMAN-IN-THE-LOOP VERIFICATION AUDIT
          </h3>
          <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800 font-mono text-xs print:bg-slate-100 print:text-black print:border-slate-300 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800/80 pb-2">
              <div className="flex items-center gap-2">
                <span className="text-slate-400 print:text-slate-600 text-[10px] uppercase">AUDIT DECISION:</span>
                {verificationData.status ? (
                  verificationData.status === 'CONFIRMED' ? (
                    <span className="px-2.5 py-0.5 rounded text-[10px] font-bold bg-emerald-950 text-emerald-300 border border-emerald-500/50 print:bg-emerald-100 print:text-emerald-900">
                      CONFIRMED
                    </span>
                  ) : verificationData.status === 'REJECTED / FALSE POSITIVE' ? (
                    <span className="px-2.5 py-0.5 rounded text-[10px] font-bold bg-rose-950 text-rose-300 border border-rose-500/50 print:bg-rose-100 print:text-rose-900">
                      REJECTED / FALSE POSITIVE
                    </span>
                  ) : (
                    <span className="px-2.5 py-0.5 rounded text-[10px] font-bold bg-amber-950 text-amber-300 border border-amber-500/50 print:bg-amber-100 print:text-amber-900">
                      UNKNOWN / NEEDS REVIEW
                    </span>
                  )
                ) : (
                  <span className="px-2.5 py-0.5 rounded text-[10px] font-bold bg-slate-800 text-slate-400 border border-slate-700 print:bg-slate-200 print:text-slate-800">
                    PENDING OPERATOR REVIEW
                  </span>
                )}
              </div>

              {verificationData.updated_at && (
                <div className="text-[10px] text-slate-400 print:text-slate-600">
                  TIMESTAMP: {new Date(verificationData.updated_at).toLocaleString()}
                </div>
              )}
            </div>

            <div>
              <span className="text-slate-400 print:text-slate-600 block text-[10px] uppercase mb-1">OPERATOR OBSERVATION NOTE:</span>
              <p className="text-xs text-slate-200 print:text-black italic bg-slate-950/60 print:bg-transparent p-2.5 rounded-xl border border-slate-800 print:border-none">
                {verificationData.note ? `"${verificationData.note}"` : "No operator observation note logged."}
              </p>
            </div>

            <div className="text-[10px] text-slate-500 print:text-slate-600">
              Note: Human verification operates as a non-destructive audit layer. The system classification ({activeDet.object_type}) and machine-learned telemetry remain strictly preserved.
            </div>
          </div>
        </div>

        {/* ─── 6. RISK FACTOR BREAKDOWN ─────────────────────────────────────── */}
        {activeDet.factor_breakdown && (
          <div className="page-break-avoid space-y-3">
            <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
              <BarChart2 className="w-4 h-4 text-cyan-400 print:text-black" />
              5. EXPLAINABLE RISK FACTOR BREAKDOWN (Backend Risk Engine)
            </h3>
            <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800 font-mono text-xs print:bg-slate-100 print:text-black print:border-slate-300 space-y-2.5">
              {Object.entries(activeDet.factor_breakdown).map(([key, score]) => (
                <div key={key} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-300 print:text-black">{FACTOR_LABELS[key] || key}</span>
                    <span className="text-cyan-400 print:text-black font-bold">{score} pts</span>
                  </div>
                  <div className="w-full bg-slate-800 print:bg-slate-300 h-1.5 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-600 to-cyan-400 print:bg-slate-800"
                      style={{ width: `${Math.max(0, Math.min(100, ((score as number) / 30) * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
              <div className="pt-2 text-[10px] text-slate-400 print:text-slate-600 flex items-center justify-between">
                <span>Aggregated Environmental & Navigational Threat Score:</span>
                <span className="font-bold text-cyan-300 print:text-black">{activeDet.risk_score} / 100 ({activeDet.risk_level})</span>
              </div>
            </div>
          </div>
        )}

        {/* ─── 7. SONAR IMAGE & BOUNDING BOX VISUALIZATION ─────────────────── */}
        <div className="page-break-avoid space-y-3">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400 print:text-black" />
            6. SIDE-SCAN SONAR RADIOMETRIC VISUALIZATION & BOUNDING BOX
          </h3>
          <div className="relative aspect-[21/9] min-h-[220px] sm:min-h-[260px] rounded-2xl overflow-hidden bg-slate-950 border border-slate-800 print:border-slate-500 print:bg-slate-950">
            <img
              src={activeDet.image_url || "/static/sonar_images/son-001_fishing_net.jpg"}
              alt={`Sonar Imagery for ${activeDet.object_type}`}
              className="w-full h-full object-cover block"
              style={{ filter: 'sepia(0.6) saturate(1.8) hue-rotate(5deg) contrast(1.15)' }}
              onError={(e) => {
                (e.target as HTMLImageElement).src = '/static/sonar_images/son-001_fishing_net.jpg';
              }}
            />
            {/* Center Nadir Guideline */}
            <div className="absolute inset-y-0 left-1/2 w-0.5 border-l border-dashed border-cyan-400/60 print:border-cyan-400 pointer-events-none z-10" />

            {/* Bounding Box corresponding to SonarCanvas */}
            {activeDet.bbox && (
              <div
                className="absolute border-2 border-cyan-400 print:border-red-500 bg-cyan-500/20 print:bg-red-500/20 shadow-lg shadow-cyan-500/30 transition-all rounded-sm z-10"
                style={{
                  left: bboxLeft,
                  top: bboxTop,
                  width: bboxWidth,
                  height: bboxHeight,
                }}
              >
                <div className="absolute -top-5 left-0 px-1.5 py-0.5 rounded bg-ocean-950/95 print:bg-black print:text-white text-[9px] font-mono text-cyan-300 border border-cyan-500/40 print:border-black whitespace-nowrap z-20">
                  {activeDet.detection_code}: {activeDet.object_type} ({Math.round(activeDet.confidence * 100)}%)
                </div>
              </div>
            )}

            <div className="absolute bottom-3 right-3 px-2 py-1 rounded bg-ocean-950/90 print:bg-slate-900 print:text-cyan-300 font-mono text-[10px] text-cyan-400 border border-cyan-500/30 print:border-slate-700 z-10">
              BBOX: [X: {activeDet.bbox?.x.toFixed(2)}, Y: {activeDet.bbox?.y.toFixed(2)}, W: {activeDet.bbox?.w.toFixed(2)}, H: {activeDet.bbox?.h.toFixed(2)}]
            </div>
          </div>
        </div>

        {/* ─── Actionable Recommendation ────────────────────────────────────── */}
        <div className="page-break-avoid space-y-2">
          <h3 className="font-mono text-xs font-bold text-cyan-400 print:text-black uppercase tracking-wider">
            7. RECOMMENDED OPERATIONAL ACTION
          </h3>
          <div className="p-4 rounded-2xl bg-cyan-950/30 print:bg-slate-100 border border-cyan-500/30 print:border-black text-xs text-slate-200 print:text-black leading-relaxed">
            <strong className="text-cyan-300 print:text-black">Hydrographic Dispatch Protocol:</strong> {activeDet.recommendation}
          </div>
        </div>

        {/* ─── 8. PROTOTYPE DISCLOSURE ──────────────────────────────────────── */}
        <div className="page-break-avoid p-4 rounded-2xl bg-slate-900/60 border border-amber-500/30 font-mono text-[11px] text-amber-300/90 print:border-black print:text-black print:bg-slate-100 leading-relaxed flex items-start gap-2.5">
          <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5 print:text-black" />
          <span>
            <strong>Prototype Disclosure:</strong> This report is generated by the MarineEye prototype. The current detection layer uses deterministic prototype scenarios for demonstration and is intended to be replaced by a trained sonar-specific detection model in production.
          </span>
        </div>

        {/* Signatures & Certification */}
        <div className="page-break-avoid pt-6 border-t border-slate-800 print:border-black flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6 font-mono text-xs text-slate-400 print:text-black">
          <div className="space-y-1">
            <div className="text-slate-200 print:text-black font-bold">
              CERTIFIED SURVEYOR SIGNATURE
            </div>
            <div className="font-sans italic text-cyan-400 print:text-black text-sm">
              {surveyor}
            </div>
            <div className="text-[10px]">
              {organization}
            </div>
          </div>

          <div className="text-left sm:text-right space-y-1">
            <div className="text-slate-200 print:text-black font-bold">
              SYSTEM ARCHITECTURE STATUS
            </div>
            <div className="text-emerald-400 print:text-black font-bold">
              DETERMINISTIC SIMULATION ENGINE • VERIFIED
            </div>
            <div className="text-[10px]">
              MarineEye Autonomous Intelligence Platform v2.0
            </div>
          </div>
        </div>

      </div>

    </div>
  );
};
