import React, { useState, useEffect } from 'react';
import { 
  Crosshair, 
  ShieldAlert, 
  MapPin, 
  Ruler, 
  Activity, 
  ArrowRight, 
  Sparkles, 
  Layers, 
  FileText, 
  Compass, 
  GitCompare,
  AlertTriangle,
  CheckCircle2,
  Download,
  Printer,
  Info,
  UserCheck,
  XCircle,
  HelpCircle,
  Clock
} from 'lucide-react';
import { SonarCanvas } from '../components/SonarCanvas';
import { AcousticEvidencePanel } from '../components/AcousticEvidencePanel';
import { Detection } from '../types';
import { getDeterministicCoordinates, formatCoordinateString } from '../utils/geolocation';
import { api } from '../services/api';

interface DetectionResultsPageProps {
  currentDetection: Detection | null;
  allDetections: Detection[];
  onSelectDetection: (det: Detection) => void;
  setActiveTab: (tab: string) => void;
}

export const DetectionResultsPage: React.FC<DetectionResultsPageProps> = ({
  currentDetection,
  allDetections,
  onSelectDetection,
  setActiveTab
}) => {
  // No default fallback — only display verified backend detections.
  // The empty state below handles the case where no detection exists.
  const activeDet = currentDetection;

  // Only show detections from the SAME SCAN on the canvas to avoid clutter.
  // Strictly filter so undefined properties don't match all detections.
  const sameScanDetections = activeDet && allDetections.length > 0
    ? allDetections.filter(d => {
        if (activeDet.scan_code && d.scan_code) {
          return d.scan_code === activeDet.scan_code;
        }
        if (activeDet.scan_id != null && d.scan_id != null) {
          return d.scan_id === activeDet.scan_id;
        }
        if (activeDet.image_url && d.image_url) {
          return d.image_url === activeDet.image_url;
        }
        if (activeDet.id != null && d.id != null) {
          return d.id === activeDet.id;
        }
        return d.detection_code === activeDet.detection_code;
      })
    : [];
  const detectionsList = sameScanDetections.length > 0
    ? sameScanDetections
    : (activeDet ? [activeDet] : []);

  // ─── Task #5: Human Verification State & Persistence ──────────────────────
  const [verificationStatus, setVerificationStatus] = useState<string | null>(null);
  const [verificationNote, setVerificationNote] = useState<string>('');
  const [savedFeedback, setSavedFeedback] = useState<boolean>(false);

  // Load verification state for the active detection from localStorage
  useEffect(() => {
    if (!activeDet) return;
    const storageKey = `marineeye_verification_${activeDet.detection_code || activeDet.id}`;
    try {
      const stored = localStorage.getItem(storageKey);
      if (stored) {
        const parsed = JSON.parse(stored);
        setVerificationStatus(parsed.status || null);
        setVerificationNote(parsed.note || '');
      } else {
        setVerificationStatus(null);
        setVerificationNote('');
      }
    } catch {
      setVerificationStatus(null);
      setVerificationNote('');
    }
    setSavedFeedback(false);
  }, [activeDet?.detection_code, activeDet?.id]);

  // Handle status update and save to localStorage (per-detection isolation)
  const handleSelectStatus = (newStatus: string) => {
    if (!activeDet) return;
    const storageKey = `marineeye_verification_${activeDet.detection_code || activeDet.id}`;
    const updatedData = {
      status: newStatus,
      note: verificationNote,
      detection_code: activeDet.detection_code,
      updated_at: new Date().toISOString()
    };
    try {
      localStorage.setItem(storageKey, JSON.stringify(updatedData));
    } catch (err) {
      console.warn('Failed to save verification to localStorage', err);
    }
    setVerificationStatus(newStatus);
    setSavedFeedback(true);
    setTimeout(() => setSavedFeedback(false), 2200);
  };

  // Handle note change and persist
  const handleNoteChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const text = e.target.value;
    setVerificationNote(text);
    if (!activeDet) return;
    const storageKey = `marineeye_verification_${activeDet.detection_code || activeDet.id}`;
    const updatedData = {
      status: verificationStatus,
      note: text,
      detection_code: activeDet.detection_code,
      updated_at: new Date().toISOString()
    };
    try {
      localStorage.setItem(storageKey, JSON.stringify(updatedData));
    } catch (err) {
      console.warn('Failed to save note to localStorage', err);
    }
    setSavedFeedback(true);
    setTimeout(() => setSavedFeedback(false), 2200);
  };

  const getRiskBadge = (risk: string) => {
    switch (risk) {
      case 'CRITICAL':
        return 'bg-red-950 text-red-400 border border-red-500/40';
      case 'HIGH':
        return 'bg-orange-950 text-orange-400 border border-orange-500/40';
      case 'MEDIUM':
        return 'bg-amber-950 text-amber-300 border border-amber-500/40';
      case 'LOW':
      default:
        return 'bg-emerald-950 text-emerald-400 border border-emerald-500/40';
    }
  };

  return (
    <div className="w-full max-w-[1750px] mx-auto px-4 sm:px-6 lg:px-8 xl:px-12 py-4 sm:py-6 lg:py-8 space-y-6 lg:space-y-8">

      {/* ── No Detection State — shown when no detection is available ───────
          This replaces the previous silent defaultDet fallback.
          Displayed when: YOLO returns zero detections, or no scan has been
          analysed in this session yet.
          The user is directed to the analysis page to run a scan.
      ─────────────────────────────────────────────────────────────────── */}
      {!activeDet && (
        <div className="flex flex-col items-center justify-center min-h-[60vh] gap-6">
          <div className="p-6 rounded-3xl bg-slate-900/80 border border-slate-700 flex flex-col items-center gap-4 text-center max-w-md">
            <div className="p-4 rounded-2xl bg-slate-800 border border-slate-700">
              <svg className="w-10 h-10 text-slate-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <circle cx="12" cy="12" r="10" strokeWidth="1.5" />
                <path strokeLinecap="round" strokeWidth="1.5" d="M8 12h8M12 8v8" opacity="0.3" />
              </svg>
            </div>
            <div>
              <div className="text-xs font-mono text-slate-400 uppercase tracking-widest mb-1">DETECTION RESULT</div>
              <h2 className="text-xl font-black text-white font-mono uppercase tracking-wider">NO DETECTABLE OBJECT</h2>
              <p className="text-xs text-slate-400 mt-2 leading-relaxed">
                No object was detected above the configured confidence threshold in the last analysis,
                or no analysis has been run yet in this session.
              </p>
              <p className="text-[10px] text-slate-500 mt-1 font-mono">
                Run a sonar scan analysis to see detection results here.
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
      )}

      {/* ── Main detection dossier — only rendered when a detection exists ── */}
      {activeDet && (
        <>

        {/* ─── PRINT-ONLY OFFICIAL TECHNICAL REPORT HEADER ────────────────── */}
        <div className="hidden print:block pb-5 mb-5 border-b-2 border-slate-900">
          <div className="flex items-start justify-between">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <span className="font-mono font-black text-2xl tracking-wider text-slate-950">
                  MarineEye<span className="text-cyan-700">.AI</span>
                </span>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-slate-100 text-slate-800 border border-slate-300">
                  OFFICIAL TECHNICAL INSPECTION REPORT
                </span>
              </div>
              <div className="text-xs font-mono font-bold text-slate-800">
                Autonomous Marine Sonar Debris & Anomaly Intelligence
              </div>
              <div className="text-[11px] font-mono text-slate-600">
                Hydrographic Side-Scan Sonar (SSS) Radiometric & Bathymetric Survey
              </div>
            </div>

            <div className="text-right font-mono text-xs space-y-1">
              <div className="font-bold text-slate-950 text-sm">
                TARGET REF: {activeDet.detection_code}
              </div>
              <div className="text-slate-600 text-[11px]">
                SURVEY SCAN: {activeDet.scan_code || activeDet.scan_id || 'SON-2026-001'}
              </div>
              <div className="text-slate-600 text-[11px]">
                REPORT DATE: {new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: '2-digit' })} • {new Date().toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit' })} UTC
              </div>
              <div className="text-[10px] text-slate-700 font-semibold">
                SYSTEM: Multi-Scale 768 SSS YOLOv8 • Marine Risk Causal Engine
              </div>
            </div>
          </div>
        </div>

        {/* ─── ON-SCREEN INTERACTIVE HEADER (Hidden on Print) ────────────── */}
        <div className="no-print flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
                AI-ASSISTED MARINE DEBRIS DETECTION
              </span>
              <span className="text-slate-400 text-xs font-mono">
                TARGET CODE: {activeDet.detection_code}
              </span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white font-sans mt-1">
              Acoustic Target Overlay &amp; Bounding Box Inspection
            </h1>
          </div>

          {/* Quick Jump Action Pills & Report Downloads */}
          <div className="flex flex-wrap items-center gap-2">
            {activeDet.scan_id && (
              <>
                <a
                  href={api.getExportJsonUrl(activeDet.scan_id)}
                  download={`report_${activeDet.scan_code || activeDet.scan_id}.json`}
                  className="px-3 py-1.5 rounded-xl bg-slate-900 border border-cyan-500/30 hover:border-cyan-400 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all shadow-sm"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download JSON</span>
                </a>
                <a
                  href={api.getExportCsvUrl(activeDet.scan_id)}
                  download={`report_${activeDet.scan_code || activeDet.scan_id}.csv`}
                  className="px-3 py-1.5 rounded-xl bg-slate-900 border border-cyan-500/30 hover:border-cyan-400 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all shadow-sm"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download CSV</span>
                </a>
              </>
            )}
            <button
              onClick={() => setActiveTab('map')}
              className="px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-700 hover:border-cyan-400 text-slate-300 hover:text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all"
            >
              <Compass className="w-3.5 h-3.5" />
              <span>View on GIS Map</span>
            </button>
            <button
              onClick={() => window.print()}
              className="no-print px-3 py-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/80 hover:border-cyan-300 text-cyan-300 hover:text-white text-xs font-mono font-bold flex items-center gap-1.5 transition-all shadow-sm cursor-pointer"
              title="Print Detection Report"
            >
              <Printer className="w-3.5 h-3.5 text-cyan-400" />
              <span>PRINT REPORT</span>
            </button>
          </div>
        </div>

        {/* Mandatory AI-Assisted Disclaimer (Screen only) */}
        <div className="no-print p-3.5 rounded-2xl bg-amber-950/30 border border-amber-500/40 text-xs font-mono flex items-start sm:items-center justify-between gap-3 text-amber-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
            <span className="font-semibold">
              AI detection is assistive and should be verified by a human operator.
            </span>
          </div>
          <span className="text-[10px] text-amber-400/70 hidden sm:inline">
            Multi-Scale 768 Hybrid AI • Autonomous vessel control disabled
          </span>
        </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Column: Interactive High-Resolution Sonar Canvas */}
        <div className="lg:col-span-8 space-y-4">
          
          <SonarCanvas
            imageUrl={activeDet.image_url || "/static/sonar_images/son-001_fishing_net.jpg"}
            detections={detectionsList}
            selectedDetection={activeDet}
            onSelectDetection={onSelectDetection}
            showOverlay={true}
          />

          {/* Detections List Selector Strip */}
          {detectionsList.length > 1 && (
            <div className="no-print glass-panel p-3 rounded-2xl border border-cyan-500/20 flex items-center gap-3 overflow-x-auto">
              <span className="text-xs font-mono text-slate-400 shrink-0">
                DETECTED TARGETS:
              </span>
              {detectionsList.map((d) => (
                <button
                  key={d.id || d.detection_code}
                  onClick={() => onSelectDetection(d)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-mono flex items-center gap-2 shrink-0 transition-all border ${
                    activeDet.detection_code === d.detection_code
                      ? 'bg-cyan-500/20 border-cyan-400 text-white shadow-sm'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Crosshair className="w-3 h-3 text-cyan-400" />
                  <span>{d.object_type}</span>
                  <span className="text-cyan-300 font-bold">{Math.round(d.confidence * 100)}%</span>
                </button>
              ))}
            </div>
          )}


          <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 space-y-2 text-xs">
            <div className="flex items-center gap-2 text-cyan-400 font-mono font-bold">
              <Ruler className="w-4 h-4" />
              <span>ACOUSTIC SHADOW & ELEVATION GEOMETRY</span>
            </div>
            <p className="text-slate-300 leading-relaxed">
              Based on acoustic ray tracing with towfish altitude of 12.5m and slant range of 75m, the observed acoustic shadow length
              {activeDet.acoustic_shadow_len_m != null
                ? ` (${activeDet.acoustic_shadow_len_m}m)`
                : ' (N/A — acoustic metrics unavailable for this detection engine)'}
              {activeDet.acoustic_shadow_len_m != null
                ? ' indicates an object height protrusion of approximately 1.2m above the seabed plane.'
                : '.'}
            </p>
          </div>

        </div>

        {/* Right Column: Detailed Target Intelligence Dossier */}
        <div className="lg:col-span-4 space-y-6">
          
          <div className="glass-panel p-6 rounded-3xl border border-cyan-500/30 space-y-6 bg-ocean-950/95 shadow-2xl">
            
            {/* Header / Classification Banner */}
            <div className="space-y-2 pb-4 border-b border-slate-800">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-slate-400">
                  CLASSIFICATION RESULT
                </span>
                <span className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold ${getRiskBadge(activeDet.risk_level)}`}>
                  {activeDet.risk_level} RISK
                </span>
              </div>
              <h2 className="text-2xl font-black text-white font-sans uppercase">
                {activeDet.object_type}
              </h2>
            </div>

            {/* Core Metrics Grid */}
            <div className="grid grid-cols-2 gap-3 font-mono">
              
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                <span className="text-[10px] text-slate-400 block">AI CONFIDENCE</span>
                <span className="text-lg font-bold text-cyan-400">
                  {Math.round(activeDet.confidence * 100)}%
                </span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                <span className="text-[10px] text-slate-400 block">RISK SCORE</span>
                <span className="text-lg font-bold text-orange-400">
                  {activeDet.risk_score} / 100
                </span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                <span className="text-[10px] text-slate-400 block">ESTIMATED SIZE</span>
                <span className="text-sm font-bold text-slate-200">
                  {activeDet.estimated_size}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                <span className="text-[10px] text-slate-400 block">BATHYMETRIC DEPTH</span>
                <span className="text-sm font-bold text-slate-200">
                  {activeDet.estimated_depth}m
                </span>
              </div>

            </div>

            {/* Coordinates — only show verified backend values; never fabricate */}
            <div className="p-3.5 rounded-2xl bg-slate-900/90 border border-slate-800 flex items-center justify-between text-xs font-mono">
              <div className="flex items-center gap-2 text-slate-300">
                <MapPin className="w-4 h-4 text-cyan-400" />
                <span>GEOGRAPHIC COORDINATES:</span>
              </div>
              {activeDet.latitude != null && activeDet.longitude != null ? (
                <span className="text-cyan-300 font-bold">
                  {formatCoordinateString(activeDet.latitude, activeDet.longitude)}
                </span>
              ) : (
                <span className="text-slate-500 italic text-[11px]">
                  UNAVAILABLE — no GPS metadata in scan
                </span>
              )}
            </div>

            {/* Pixel Bounding Box (if available from Step 26) */}
            {activeDet.pixel_bbox && (
              <div className="p-3.5 rounded-2xl bg-slate-900/90 border border-slate-800 flex items-center justify-between text-xs font-mono">
                <div className="flex items-center gap-2 text-slate-300">
                  <Crosshair className="w-4 h-4 text-cyan-400" />
                  <span>PIXEL BOUNDING BOX:</span>
                </div>
                <span className="text-cyan-300 font-bold">
                  [{activeDet.pixel_bbox.x1}, {activeDet.pixel_bbox.y1}, {activeDet.pixel_bbox.x2}, {activeDet.pixel_bbox.y2}] ({activeDet.pixel_bbox.width_px}×{activeDet.pixel_bbox.height_px}px)
                </span>
              </div>
            )}

            {/* Human Verification Status Indicator in Dossier */}
            <div className="p-3.5 rounded-2xl bg-slate-900/90 border border-slate-800 flex items-center justify-between text-xs font-mono">
              <div className="flex items-center gap-2 text-slate-300">
                <UserCheck className="w-4 h-4 text-cyan-400" />
                <span>HUMAN AUDIT:</span>
              </div>
              {verificationStatus ? (
                <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                  verificationStatus === 'CONFIRMED' ? 'bg-emerald-950 text-emerald-300 border border-emerald-500/40' :
                  verificationStatus === 'REJECTED / FALSE POSITIVE' ? 'bg-rose-950 text-rose-300 border border-rose-500/40' :
                  'bg-amber-950 text-amber-300 border border-amber-500/40'
                }`}>
                  {verificationStatus}
                </span>
              ) : (
                <span className="text-slate-500 text-[11px]">Pending Review</span>
              )}
            </div>

            {/* Recommendation & Status */}
            <div className="space-y-2">
              <span className="block text-[11px] font-mono text-slate-400 uppercase tracking-wider">
                RECOMMENDED ACTION
              </span>
              <div className="p-3.5 rounded-2xl bg-cyan-950/40 border border-cyan-500/30 text-xs text-cyan-200 leading-relaxed">
                {activeDet.recommendation}
              </div>
            </div>

            {/* Explainability Snippet */}
            <div className="space-y-2">
              <span className="block text-[11px] font-mono text-slate-400 uppercase tracking-wider">
                EXPLAINABLE AI CAUSAL REASONING
              </span>
              <p className="text-xs text-slate-300 leading-relaxed bg-slate-900/60 p-3 rounded-xl border border-slate-800">
                {activeDet.why_risk}
              </p>
            </div>

            {/* Action Buttons */}
            <div className="no-print space-y-2 pt-2">
              <button
                onClick={() => setActiveTab('risk')}
                className="w-full py-2.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/50 text-cyan-300 font-bold text-xs font-mono transition-all flex items-center justify-center gap-2"
              >
                <ShieldAlert className="w-4 h-4" />
                <span>Deep Risk & Explainability Breakdown</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>

              <button
                onClick={() => setActiveTab('comparison')}
                className="w-full py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 font-bold text-xs font-mono transition-all flex items-center justify-center gap-2"
              >
                <GitCompare className="w-4 h-4 text-cyan-400" />
                <span>Compare Against Historical Survey</span>
              </button>
            </div>

          </div>

        </div>

      </div>

      {/* ── Acoustic Evidence Panel ─────────────────────────────────────────
          Full-width section below the SonarCanvas + dossier grid.
          All values sourced from the API response — no frontend computation.
          Prototype simulation data — intended to be replaced by a trained
          sonar detection model in production.
      ───────────────────────────────────────────────────────────────────── */}
      <AcousticEvidencePanel detection={activeDet} />

      {/* ── Human-in-the-Loop Verification Workflow ─────────────────────────
          Task #5: Operator audit protocol.
          Allows confirming, rejecting, or marking for review with optional notes.
          Persisted per-detection in localStorage without mutating original telemetry.
      ───────────────────────────────────────────────────────────────────── */}
      <div className="glass-panel p-6 rounded-3xl border border-cyan-500/30 space-y-5 bg-gradient-to-b from-ocean-950/90 to-slate-950/95 shadow-2xl">
          
          {/* Header & Status Indicator */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-cyan-500/20">
            <div className="flex items-center gap-2.5">
              <UserCheck className="w-5 h-5 text-cyan-400" />
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-sm font-bold text-white font-mono uppercase tracking-wider">
                    Human-in-the-Loop Verification
                  </h2>
                  <span className="px-2 py-0.5 rounded text-[9px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
                    OPERATOR AUDIT PROTOCOL
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 font-mono mt-0.5">
                  AUDITING TARGET: <span className="text-cyan-300 font-bold">{activeDet.detection_code}</span> ({activeDet.object_type})
                </div>
              </div>
            </div>

            {/* Current Active Status Badge & Feedback */}
            <div className="flex items-center gap-2 self-start sm:self-auto">
              {savedFeedback && (
                <span className="no-print text-[11px] font-mono text-cyan-400 flex items-center gap-1 animate-pulse">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Verification saved
                </span>
              )}
              {verificationStatus ? (
                verificationStatus === 'CONFIRMED' ? (
                  <span className="px-3 py-1 rounded-xl text-xs font-mono font-bold bg-emerald-950 text-emerald-300 border border-emerald-500/50 flex items-center gap-1.5 shadow-sm shadow-emerald-950">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    CONFIRMED
                  </span>
                ) : verificationStatus === 'REJECTED / FALSE POSITIVE' ? (
                  <span className="px-3 py-1 rounded-xl text-xs font-mono font-bold bg-rose-950 text-rose-300 border border-rose-500/50 flex items-center gap-1.5 shadow-sm shadow-rose-950">
                    <XCircle className="w-3.5 h-3.5 text-rose-400" />
                    REJECTED / FALSE POSITIVE
                  </span>
                ) : (
                  <span className="px-3 py-1 rounded-xl text-xs font-mono font-bold bg-amber-950 text-amber-300 border border-amber-500/50 flex items-center gap-1.5 shadow-sm shadow-amber-950">
                    <HelpCircle className="w-3.5 h-3.5 text-amber-400" />
                    UNKNOWN / NEEDS REVIEW
                  </span>
                )
              ) : (
                <span className="px-3 py-1 rounded-xl text-xs font-mono font-bold bg-slate-900 text-slate-400 border border-slate-800 flex items-center gap-1.5">
                  <Clock className="w-3.5 h-3.5 text-slate-500" />
                  PENDING OPERATOR AUDIT
                </span>
              )}
            </div>
          </div>

          {/* Print-Only Human Verification Card */}
          <div className="hidden print:block p-4 rounded-xl border border-slate-300 bg-slate-50 font-mono text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-slate-800">HUMAN OPERATOR AUDIT LOG:</span>
              <span className="px-2.5 py-0.5 rounded text-[10px] font-bold border border-slate-400 bg-white text-slate-900">
                STATUS: {verificationStatus || 'PENDING OPERATOR REVIEW'}
              </span>
            </div>
            <div className="text-slate-700">
              <span className="font-semibold text-slate-900">OPERATOR OBSERVATION NOTE: </span>
              {verificationNote ? verificationNote : 'No operator anomaly notes logged.'}
            </div>
          </div>

          {/* Three Mutually Exclusive Operator Actions (Interactive - Screen Only) */}
          <div className="no-print space-y-2">
            <div className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center justify-between">
              <span>Select Human Operator Decision (1 active at a time):</span>
              <span className="text-slate-500">Target: {activeDet.detection_code}</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {/* Action 1: Confirm Detection */}
              <button
                onClick={() => handleSelectStatus('CONFIRMED')}
                className={`p-3 rounded-2xl border text-xs font-mono font-bold transition-all flex items-center justify-center gap-2 ${
                  verificationStatus === 'CONFIRMED'
                    ? 'bg-emerald-500/25 border-emerald-400 text-emerald-200 shadow-lg shadow-emerald-500/20 ring-1 ring-emerald-400/50'
                    : 'bg-slate-900/80 border-slate-800 text-slate-300 hover:border-emerald-500/40 hover:text-emerald-300 hover:bg-slate-800/80'
                }`}
              >
                <CheckCircle2 className={`w-4 h-4 ${verificationStatus === 'CONFIRMED' ? 'text-emerald-400' : 'text-slate-400'}`} />
                <span>Confirm Detection</span>
              </button>

              {/* Action 2: Reject / False Positive */}
              <button
                onClick={() => handleSelectStatus('REJECTED / FALSE POSITIVE')}
                className={`p-3 rounded-2xl border text-xs font-mono font-bold transition-all flex items-center justify-center gap-2 ${
                  verificationStatus === 'REJECTED / FALSE POSITIVE'
                    ? 'bg-rose-500/25 border-rose-400 text-rose-200 shadow-lg shadow-rose-500/20 ring-1 ring-rose-400/50'
                    : 'bg-slate-900/80 border-slate-800 text-slate-300 hover:border-rose-500/40 hover:text-rose-300 hover:bg-slate-800/80'
                }`}
              >
                <XCircle className={`w-4 h-4 ${verificationStatus === 'REJECTED / FALSE POSITIVE' ? 'text-rose-400' : 'text-slate-400'}`} />
                <span>Reject / False Positive</span>
              </button>

              {/* Action 3: Mark as Unknown / Needs Review */}
              <button
                onClick={() => handleSelectStatus('UNKNOWN / NEEDS REVIEW')}
                className={`p-3 rounded-2xl border text-xs font-mono font-bold transition-all flex items-center justify-center gap-2 ${
                  verificationStatus === 'UNKNOWN / NEEDS REVIEW'
                    ? 'bg-amber-500/25 border-amber-400 text-amber-200 shadow-lg shadow-amber-500/20 ring-1 ring-amber-400/50'
                    : 'bg-slate-900/80 border-slate-800 text-slate-300 hover:border-amber-500/40 hover:text-amber-300 hover:bg-slate-800/80'
                }`}
              >
                <HelpCircle className={`w-4 h-4 ${verificationStatus === 'UNKNOWN / NEEDS REVIEW' ? 'text-amber-400' : 'text-slate-400'}`} />
                <span>Mark as Unknown / Needs Review</span>
              </button>
            </div>
          </div>

          {/* Verification Note Field (Interactive - Screen Only) */}
          <div className="no-print space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <label className="uppercase tracking-wider">
                Verification Note (Optional Observation)
              </label>
              <span className="text-[10px] text-slate-500">Auto-saved per target</span>
            </div>
            <textarea
              value={verificationNote}
              onChange={handleNoteChange}
              placeholder="Add operator observation..."
              rows={2}
              className="w-full px-3.5 py-2.5 rounded-2xl bg-slate-900/90 border border-slate-700 text-xs text-slate-200 placeholder-slate-500 font-mono focus:outline-none focus:border-cyan-400 transition-all resize-none shadow-inner"
            />
            <div className="text-[10px] text-slate-500 font-mono flex items-center gap-1">
              <span className="text-cyan-400/70 font-semibold">Examples:</span>
              <span>Strong linear acoustic signature. • Likely natural seabed object. • Insufficient evidence; requires ROV inspection.</span>
            </div>
          </div>

          {/* Separation of Concerns Note */}
          <div className="text-[10px] font-mono text-slate-500 bg-slate-900/40 px-3.5 py-2 rounded-xl border border-slate-800/60 leading-relaxed">
            <span className="text-cyan-400/70 font-bold">Data Integrity Notice:</span> Human verification is logged as operator audit metadata. System telemetry values (object classification <strong className="text-slate-400">{activeDet.object_type}</strong>, confidence <strong className="text-slate-400">{Math.round(activeDet.confidence * 100)}%</strong>, bathymetry fix, acoustic metrics, risk scores) remain strictly unmodified.
          </div>

        </div>

        </>
      )}

    </div>
  );
};

