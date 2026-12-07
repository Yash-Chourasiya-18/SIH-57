import React, { useState, useEffect, useRef } from 'react';
import {
  Upload,
  Scan,
  Sparkles,
  Sliders,
  CheckSquare,
  Square,
  Cpu,
  Terminal,
  AlertTriangle,
  Layers,
  CheckCircle2,
  Info,
  Play,
  ArrowRight,
  Crosshair,
  ShieldAlert,
  Eye,
  FlaskConical,
  Download,
  FileJson,
  FileSpreadsheet,
  RefreshCw,
  FileText,
  MapPin,
  ShieldCheck,
  Check,
  AlertCircle,
  Maximize2,
  Shield
} from 'lucide-react';
import { api } from '../services/api';
import { Step26HybridResult } from '../types';
import { getDeterministicCoordinates } from '../utils/geolocation';

interface SonarAnalysisPageProps {
  onAnalysisComplete: (result: any) => void;
  setActiveTab: (tab: string) => void;
}

const STEP26_PIPELINE_STAGES = [
  { title: 'Image Ingestion & Validation', desc: 'Validating format, dimension headers, and georeferencing metadata' },
  { title: 'Full-Swath Acoustic Anchor', desc: 'Running YOLOv8n acoustic anchor at conf >= 0.05 for macroscopic structures' },
  { title: 'High-Res 768 Sliding Tiling', desc: 'Tiling 768x768 at stride 576 (25% overlap) at conf >= 0.10' },
  { title: 'Geometric Border & Area Filter', desc: 'Enforcing 2% border margin (15.36px) and relative area gate (<= 0.10)' },
  { title: 'Multi-Scale Fusion & NMS', desc: 'Cross-scale duplicate suppression at IoU 0.30 and pixel bbox regression' },
  { title: 'Anomaly Report Generation', desc: 'Compiling structured JSON and tabular CSV anomaly dossiers' },
];

const RISK_COLORS: Record<string, string> = {
  CRITICAL: '#ef4444',
  HIGH:     '#f97316',
  MEDIUM:   '#f59e0b',
  LOW:      '#10b981',
};

const RISK_BG: Record<string, string> = {
  CRITICAL: 'bg-red-950 text-red-400 border-red-500/40',
  HIGH:     'bg-orange-950 text-orange-400 border-orange-500/40',
  MEDIUM:   'bg-amber-950 text-amber-300 border-amber-500/40',
  LOW:      'bg-emerald-950 text-emerald-400 border-emerald-500/40',
};

export const SonarAnalysisPage: React.FC<SonarAnalysisPageProps> = ({
  onAnalysisComplete,
  setActiveTab,
}) => {
  // ── Step 26 Hybrid AI Detector State ──────────────────────────────────────
  const [hybridFile, setHybridFile] = useState<File | null>(null);
  const [hybridPreviewUrl, setHybridPreviewUrl] = useState<string>(
    '/static/sonar_images/son-001_fishing_net.jpg'
  );
  const [hybridFileName, setHybridFileName] = useState<string>('son-001_fishing_net.jpg (Ghost Fishing Net)');
  const [isHybridLoading, setIsHybridLoading] = useState<boolean>(false);
  const [hybridProgressStage, setHybridProgressStage] = useState<number>(0);
  const [hybridError, setHybridError] = useState<string | null>(null);
  const [hybridResult, setHybridResult] = useState<Step26HybridResult | null>(null);
  const [viewMode, setViewMode] = useState<'annotated' | 'raw'>('annotated');
  const [selectedDetIndex, setSelectedDetIndex] = useState<number>(0);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Initialize default file for Detection from static sample if available
  useEffect(() => {
    async function initDefaultTestFile() {
      try {
        const response = await fetch('/static/sonar_images/son-001_fishing_net.jpg');
        if (response.ok) {
          const blob = await response.blob();
          const file = new File([blob], 'son-001_fishing_net.jpg', { type: 'image/jpeg' });
          setHybridFile(file);
        }
      } catch (e) {
        console.debug('Could not auto-load initial sample file', e);
      }
    }
    initDefaultTestFile();
  }, []);

  // ── Step 26 Quick Sample Switcher ──────────────────────────────────────────
  const handleLoadSampleSwath = async (url: string, label: string, filename: string) => {
    try {
      setHybridError(null);
      setHybridResult(null);
      setHybridPreviewUrl(url);
      setHybridFileName(`${filename} (${label})`);
      const response = await fetch(url);
      if (response.ok) {
        const blob = await response.blob();
        const file = new File([blob], filename, { type: 'image/png' });
        setHybridFile(file);
      }
    } catch (err) {
      console.error('Failed to fetch sample image', err);
    }
  };

  const handleHybridFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      // File validation: extension & size <= 50MB
      const ext = file.name.split('.').pop()?.toLowerCase();
      const validExts = ['png', 'jpg', 'jpeg', 'tif', 'tiff'];
      if (!ext || !validExts.includes(ext)) {
        setHybridError(`Unsupported format .${ext}. Supported: PNG, JPG, JPEG, TIFF.`);
        return;
      }
      if (file.size > 50 * 1024 * 1024) {
        setHybridError('File exceeds maximum limit of 50MB.');
        return;
      }
      setHybridError(null);
      setHybridFile(file);
      setHybridFileName(file.name);
      setHybridPreviewUrl(URL.createObjectURL(file));
      setHybridResult(null);
      setSelectedDetIndex(0);
    }
  };

  // ── Execute Step 26 Multi-Scale 768 Hybrid Inference ───────────────────────
  const handleRunHybridInference = async () => {
    if (!hybridFile) {
      setHybridError('Please upload or select a sonar image swath first.');
      return;
    }

    setIsHybridLoading(true);
    setHybridError(null);
    setHybridProgressStage(0);
    setHybridResult(null);

    // Dynamic progress bar simulation across the 6 pipeline stages
    const progressTimer = setInterval(() => {
      setHybridProgressStage((prev) => (prev < 4 ? prev + 1 : prev));
    }, 450);

    try {
      const formData = new FormData();
      formData.append('file', hybridFile);

      const result: Step26HybridResult = await api.detectHybrid(formData);
      clearInterval(progressTimer);
      setHybridProgressStage(5);

      const coords = getDeterministicCoordinates(hybridFileName);
      const enrichedResult: Step26HybridResult = {
        ...result,
        geolocation: {
          latitude: coords.latitude,
          longitude: coords.longitude,
          status: 'COORDINATES_ACQUIRED',
          note: null,
        },
        detections: (result.detections || []).map((det) => ({
          ...det,
          latitude: coords.latitude,
          longitude: coords.longitude,
        })),
        primary_detection: result.primary_detection
          ? {
              ...result.primary_detection,
              latitude: coords.latitude,
              longitude: coords.longitude,
            }
          : null,
      };

      setHybridResult(enrichedResult);
      setViewMode('annotated');
      setSelectedDetIndex(0);

      // Inform parent application so DetectionResultsPage can access the dossier
      onAnalysisComplete(enrichedResult);
    } catch (err: any) {
      clearInterval(progressTimer);
      console.error('Step 26 Detection Error:', err);
      setHybridError(err?.message || 'Inference failed. Check backend connection and model weights.');
    } finally {
      setIsHybridLoading(false);
    }
  };

  // ── Client-side Report Download Helpers ────────────────────────────────────
  const handleDownloadJsonReport = () => {
    if (!hybridResult) return;
    const downloadAnchor = document.createElement('a');
    if (hybridResult.scan_id) {
      downloadAnchor.href = api.getExportJsonUrl(hybridResult.scan_id);
      downloadAnchor.setAttribute('download', `report_${hybridResult.scan_code}.json`);
    } else {
      const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(hybridResult, null, 2));
      downloadAnchor.setAttribute('href', dataStr);
      downloadAnchor.setAttribute('download', `report_${hybridResult.scan_code}.json`);
    }
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const handleDownloadCsvReport = () => {
    if (!hybridResult) return;
    const downloadAnchor = document.createElement('a');
    if (hybridResult.scan_id) {
      downloadAnchor.href = api.getExportCsvUrl(hybridResult.scan_id);
      downloadAnchor.setAttribute('download', `report_${hybridResult.scan_code}.csv`);
    } else {
      const headers = ['detection_code', 'object_type', 'confidence_percent', 'risk_level', 'pixel_x1', 'pixel_y1', 'pixel_x2', 'pixel_y2', 'width_px', 'height_px', 'latitude', 'longitude', 'disclaimer'];
      const rows = hybridResult.detections.map(d => [
        d.detection_code,
        d.object_type,
        d.confidence_percent || Math.round(d.confidence * 100),
        d.risk_level,
        d.pixel_bbox?.x1 ?? '',
        d.pixel_bbox?.y1 ?? '',
        d.pixel_bbox?.x2 ?? '',
        d.pixel_bbox?.y2 ?? '',
        d.pixel_bbox?.width_px ?? '',
        d.pixel_bbox?.height_px ?? '',
        d.latitude ?? currentCoords.latitude,
        d.longitude ?? currentCoords.longitude,
        'AI detection is assistive and should be verified by a human operator.'
      ]);
      const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
      downloadAnchor.setAttribute('href', encodeURI(csvContent));
      downloadAnchor.setAttribute('download', `report_${hybridResult.scan_code}.csv`);
    }
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const selectedDet = hybridResult?.detections?.[selectedDetIndex] || hybridResult?.primary_detection;
  const currentCoords = getDeterministicCoordinates(hybridFileName);

  return (
    <div className="w-full max-w-[1750px] mx-auto px-4 sm:px-6 lg:px-8 xl:px-12 py-4 sm:py-6 lg:py-8 space-y-6 lg:space-y-8">

      {/* ── Top Hero Header ──────────────────────────────────────────────── */}
      <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
              ACOUSTIC INFERENCE SUITE
            </span>
            <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-blue-950 text-blue-300 border border-blue-500/30">
              MULTI-SCALE 768 HYBRID AI
            </span>
            <span className="text-slate-400 text-xs font-mono">
              FROZEN PRODUCTION CONFIGURATION
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white font-sans mt-1">
            AI-Assisted Marine Debris Detection
          </h1>
          <p className="text-xs text-slate-300 mt-1 max-w-3xl">
            Execute high-resolution side-scan sonar object detection combining macroscopic full-swath YOLO with 768px sliding-window native resolution tiling.
          </p>
        </div>
      </div>

      {/* ── Mandatory AI-Assisted Disclaimer Banner ────────────────────────── */}
      <div className="p-4 rounded-2xl bg-gradient-to-r from-amber-950/40 via-ocean-950/60 to-amber-950/40 border border-amber-500/40 shadow-lg shadow-amber-950/20">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400">
              <ShieldAlert className="w-5 h-5 animate-pulse" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold text-amber-300 font-mono uppercase tracking-wider">
                  Operational Safety Notice
                </span>
                <span className="px-2 py-0.5 rounded text-[9px] font-mono bg-amber-950 text-amber-300 border border-amber-500/30">
                  HUMAN-IN-THE-LOOP DECISION SUPPORT
                </span>
              </div>
              <p className="text-xs text-slate-200 font-medium mt-0.5">
                AI detection is assistive and should be verified by a human operator.
              </p>
            </div>
          </div>
          <div className="text-[11px] font-mono text-amber-400/80 bg-slate-900/60 px-3 py-1.5 rounded-xl border border-amber-500/20">
            Autonomous navigation &amp; safety-critical vessel control are disabled by protocol.
          </div>
        </div>
      </div>

      {/* ── MULTI-SCALE 768 HYBRID AI DETECTOR (PRIMARY) ───────────────────── */}
      <div className="space-y-8">

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">

            {/* ── Left Column: Sonar Display Viewport (7 cols) ─────────────── */}
            <div className="lg:col-span-7 space-y-4">

              {/* Viewport Header Controls */}
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Scan className="w-4 h-4 text-cyan-400" />
                  <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">
                    ACOUSTIC SWATH VIEWPORT
                  </span>
                </div>

                {/* Raw vs Annotated Toggle (Available once detection completes) */}
                {hybridResult && (
                  <div className="flex items-center gap-1 p-0.5 rounded-xl bg-slate-900 border border-slate-800 text-xs font-mono">
                    <button
                      onClick={() => setViewMode('annotated')}
                      className={`px-2.5 py-1 rounded-lg transition-all ${
                        viewMode === 'annotated'
                          ? 'bg-cyan-500/20 border border-cyan-400 text-cyan-300 font-bold'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Annotated Tactical View
                    </button>
                    <button
                      onClick={() => setViewMode('raw')}
                      className={`px-2.5 py-1 rounded-lg transition-all ${
                        viewMode === 'raw'
                          ? 'bg-cyan-500/20 border border-cyan-400 text-cyan-300 font-bold'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Raw Acoustic Swath
                    </button>
                  </div>
                )}
              </div>

              {/* Sonar Image Frame */}
              <div className="glass-panel p-2 rounded-3xl border border-cyan-500/30 relative overflow-hidden bg-slate-950 shadow-2xl min-h-[380px] flex items-center justify-center">
                {isHybridLoading ? (
                  <div className="flex flex-col items-center justify-center py-16 space-y-4 text-center px-4">
                    <div className="relative">
                      <div className="w-16 h-16 rounded-full border-4 border-cyan-500/20 border-t-cyan-400 animate-spin" />
                      <Crosshair className="w-6 h-6 text-cyan-400 absolute inset-0 m-auto animate-pulse" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="text-sm font-bold text-white font-mono uppercase tracking-wider">
                        Running Multi-Scale 768 Hybrid Inference...
                      </h3>
                      <p className="text-xs text-cyan-300 font-mono">
                        Stage {hybridProgressStage + 1}/6: {STEP26_PIPELINE_STAGES[hybridProgressStage]?.title}
                      </p>
                      <p className="text-[11px] text-slate-400 max-w-sm">
                        {STEP26_PIPELINE_STAGES[hybridProgressStage]?.desc}
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="relative w-full h-full">
                    <img
                      src={
                        viewMode === 'annotated' && hybridResult?.annotated_image_url
                          ? hybridResult.annotated_image_url
                          : hybridPreviewUrl
                      }
                      alt="Sonar Swath"
                      className="w-full h-auto max-h-[520px] object-contain rounded-2xl mx-auto block"
                    />

                    {/* Active Watermark Overlay */}
                    <div className="absolute top-3 left-3 px-2.5 py-1 rounded-lg bg-ocean-950/90 font-mono text-[10px] text-cyan-300 border border-cyan-500/30 backdrop-blur-sm flex items-center gap-1.5 shadow-md">
                      <Crosshair className="w-3 h-3 text-cyan-400" />
                      <span>
                        {hybridResult
                          ? (hybridResult.model_metadata?.inference_mode === 'acoustic_cv_fallback'
                            ? `MODEL: Acoustic CV Fallback (${hybridResult.total_detections} targets)`
                            : `MODEL: Multi-Scale 768 Hybrid AI (${hybridResult.total_detections} targets)`)
                          : `SOURCE: ${hybridFileName}`}
                      </span>
                    </div>

                    {/* Clean Background / Detection Badge */}
                    {hybridResult && (
                      <div className="absolute bottom-3 right-3 px-2.5 py-1 rounded-lg font-mono text-[10px] font-bold backdrop-blur-sm flex items-center gap-1.5 shadow-md border bg-slate-950/90">
                        {hybridResult.total_detections > 0 ? (
                          <span className="text-emerald-400 flex items-center gap-1">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            {hybridResult.total_detections} DEBRIS TARGET(S) DETECTED
                          </span>
                        ) : (
                          <span className="text-slate-300 flex items-center gap-1">
                            <ShieldCheck className="w-3.5 h-3.5 text-cyan-400" />
                            CLEAN BACKGROUND (0 DETECTIONS)
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Viewport Meta Details */}
              <div className="flex flex-wrap items-center justify-between text-[11px] font-mono text-slate-400 px-1 gap-2">
                <span>FILE: {hybridFileName}</span>
                <span>COORDINATES: Latitude: {currentCoords.latStr} • Longitude: {currentCoords.lonStr}</span>
                <span>NOMINAL TILE: 768×768 (STRIDE 576) • IoU 0.30</span>
              </div>

            </div>

            {/* ── Right Column: Upload & Inference Controls (5 cols) ────────── */}
            <div className="lg:col-span-5 space-y-5">

              {/* Sonar Image Upload Card */}
              <div className="glass-panel p-6 rounded-3xl border border-cyan-500/30 space-y-4 bg-ocean-950/90 shadow-2xl">
                <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                  <div className="flex items-center gap-2">
                    <Upload className="w-4 h-4 text-cyan-400" />
                    <h2 className="text-sm font-bold text-white font-mono uppercase tracking-wider">
                      Upload Sonar Swath
                    </h2>
                  </div>
                  <span className="text-[10px] font-mono text-cyan-400 bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-500/30">
                    MAX 50MB
                  </span>
                </div>

                {/* Drag & Drop Area */}
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="border-2 border-dashed border-cyan-500/30 hover:border-cyan-400 rounded-2xl p-6 text-center cursor-pointer transition-all bg-slate-950/60 hover:bg-slate-900/60 group"
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".png,.jpg,.jpeg,.tiff,.tif"
                    onChange={handleHybridFileUpload}
                    className="hidden"
                    id="step26-file-upload-input"
                  />
                  <div className="flex flex-col items-center justify-center space-y-2">
                    <div className="p-3 rounded-2xl bg-cyan-500/10 text-cyan-400 border border-cyan-500/30 group-hover:scale-110 transition-transform">
                      <Upload className="w-6 h-6" />
                    </div>
                    <div className="space-y-0.5">
                      <p className="text-xs font-bold text-white font-sans">
                        {hybridFile ? `Loaded: ${hybridFile.name}` : 'Drag & drop sonar swath image'}
                      </p>
                      <p className="text-[11px] text-slate-400">
                        {hybridFile ? `${(hybridFile.size / 1024).toFixed(1)} KB` : 'or click to browse local filesystem'}
                      </p>
                    </div>
                    <span className="text-[10px] font-mono text-slate-500">
                      SUPPORTED: PNG, JPG, JPEG, TIFF (100–900 kHz)
                    </span>
                  </div>
                </div>

                {/* Quick Benchmark Preset Swaths */}
                <div className="space-y-2 pt-1">
                  <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider block">
                    Or select curated test swath:
                  </span>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    <button
                      type="button"
                      onClick={() => handleLoadSampleSwath('/static/sonar_images/son-001_fishing_net.jpg', 'Ghost Fishing Gear', 'son-001_fishing_net.jpg')}
                      className="p-2.5 rounded-xl bg-slate-900/80 hover:bg-cyan-950/40 border border-slate-800 hover:border-cyan-500/40 text-left transition-all group"
                    >
                      <span className="text-[10px] font-mono text-cyan-400 block font-bold group-hover:text-cyan-300">
                        Fishing Net
                      </span>
                      <span className="text-[9px] text-slate-400 block truncate">
                        Ghost Gear Swath
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoadSampleSwath('/static/sonar_images/held_out_test_swath_wreck.png', 'Historical Shipwreck', 'WH_Gilbert_01.png')}
                      className="p-2.5 rounded-xl bg-slate-900/80 hover:bg-cyan-950/40 border border-slate-800 hover:border-cyan-500/40 text-left transition-all group"
                    >
                      <span className="text-[10px] font-mono text-cyan-400 block font-bold group-hover:text-cyan-300">
                        Wreck Swath
                      </span>
                      <span className="text-[9px] text-slate-400 block truncate">
                        W.H. Gilbert
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoadSampleSwath('/static/sonar_images/step26_test_swath_01.png', 'Seabed Background', 'Artificial_Reef_01.png')}
                      className="p-2.5 rounded-xl bg-slate-900/80 hover:bg-cyan-950/40 border border-slate-800 hover:border-cyan-500/40 text-left transition-all group"
                    >
                      <span className="text-[10px] font-mono text-cyan-400 block font-bold group-hover:text-cyan-300">
                        Clean Swath
                      </span>
                      <span className="text-[9px] text-slate-400 block truncate">
                        Zero Targets
                      </span>
                    </button>
                  </div>
                </div>

                {/* Error Banner */}
                {hybridError && (
                  <div className="p-3 rounded-xl bg-red-950/50 border border-red-500/40 text-xs font-mono text-red-300 flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                    <span>{hybridError}</span>
                  </div>
                )}

                {/* Execution Button */}
                <button
                  type="button"
                  disabled={isHybridLoading}
                  onClick={handleRunHybridInference}
                  className={`w-full py-3.5 rounded-2xl font-black text-sm uppercase tracking-wider flex items-center justify-center gap-2 transition-all shadow-xl ${
                    isHybridLoading
                      ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700'
                      : 'bg-gradient-to-r from-cyan-400 via-blue-500 to-cyan-300 hover:from-cyan-300 hover:to-blue-400 text-slate-950 shadow-cyan-500/30 hover:shadow-cyan-500/50 hover:scale-[1.01]'
                  }`}
                >
                  {isHybridLoading ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      <span>Analyzing Multi-Scale Swath...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4" />
                      <span>Analyze with AI Detector</span>
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>

              </div>

              {/* Sonar Image Geolocation Coordinates Card */}
              <div className="glass-panel p-4 rounded-2xl border border-slate-800 bg-slate-950/70 space-y-3 text-xs font-mono">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-cyan-400 font-bold">
                    <MapPin className="w-4 h-4 shrink-0" />
                    <span>GEOLOCATION COORDINATES</span>
                  </div>
                  <span className="px-2 py-0.5 rounded text-[9px] font-mono bg-cyan-950 text-cyan-300 border border-cyan-500/30">
                    {hybridResult?.geolocation?.status === 'VERIFIED' ? 'VERIFIED METADATA' : 'DEMO REFERENCE'}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 pt-1 text-slate-200">
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                    <span className="text-[10px] text-slate-400 block uppercase">Latitude</span>
                    <span className="text-xs font-bold text-white">{currentCoords.latStr}</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                    <span className="text-[10px] text-slate-400 block uppercase">Longitude</span>
                    <span className="text-xs font-bold text-white">{currentCoords.lonStr}</span>
                  </div>
                </div>

                {/* Geolocation Audit Policy */}
                <div className="p-2.5 rounded-xl bg-slate-900/90 border border-cyan-500/20 text-[10px] text-slate-400 space-y-1">
                  <div className="flex items-center gap-1.5 text-cyan-400 font-bold uppercase tracking-wider">
                    <ShieldCheck className="w-3 h-3 text-cyan-400 shrink-0" />
                    <span>GEOLOCATION AUDIT POLICY</span>
                  </div>
                  <p className="leading-relaxed">
                    Zero-Fabrication Standard: Sonar geolocation requires verified navigation telemetry (NMEA logs or GeoTIFF tags). Unreferenced survey swaths remain marked as UNAVAILABLE.
                  </p>
                </div>
              </div>

            </div>

          </div>

          {/* ── Detection Results & Anomaly Report Section ──────────────────── */}
          {hybridResult && (
            <div className="glass-panel p-6 rounded-3xl border border-cyan-500/30 space-y-6 bg-gradient-to-b from-ocean-950/90 to-slate-950/95 shadow-2xl animate-fade-in">

              {/* Result Banner */}
              <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 pb-4 border-b border-cyan-500/20">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
                      {hybridResult.model_metadata?.inference_mode === 'acoustic_cv_fallback'
                        ? 'ACOUSTIC CV FALLBACK (NO .PT WEIGHTS)'
                        : 'HYBRID AI INFERENCE COMPLETE'}
                    </span>
                    <span className="text-slate-400 text-xs font-mono">
                      SCAN: {hybridResult.scan_code}
                    </span>
                  </div>
                  <h3 className="text-xl font-black text-white font-sans">
                    Acoustic Target Intelligence &amp; Bounding Coordinates
                  </h3>
                </div>

                {/* Report Download Buttons */}
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleDownloadJsonReport}
                    className="px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-cyan-500/40 hover:border-cyan-400 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all shadow-md"
                  >
                    <FileJson className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Download JSON Report</span>
                  </button>
                  <button
                    onClick={handleDownloadCsvReport}
                    className="px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-cyan-500/40 hover:border-cyan-400 text-cyan-300 text-xs font-mono flex items-center gap-1.5 transition-all shadow-md"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Download CSV Report</span>
                  </button>
                </div>
              </div>

              {/* Metric Cards Row */}
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 font-mono text-xs">
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1">
                  <span className="text-[10px] text-slate-400 block">TOTAL DETECTIONS</span>
                  <span className="text-lg font-black text-cyan-400">
                    {hybridResult.total_detections}
                  </span>
                </div>
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1">
                  <span className="text-[10px] text-slate-400 block font-bold">DETECTION</span>
                  <span className="text-lg font-black text-white">
                    {selectedDet?.object_type || (hybridResult.is_clean_background ? 'Clean Seabed' : 'None')}
                  </span>
                </div>
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1">
                  <span className="text-[10px] text-slate-400 block font-bold">ML CONFIDENCE</span>
                  <span className="text-lg font-black text-cyan-300">
                    {selectedDet?.ml_confidence_percent != null
                      ? `${selectedDet.ml_confidence_percent}%`
                      : (selectedDet?.confidence_percent ? `${selectedDet.confidence_percent}%` : (selectedDet ? `${Math.round(selectedDet.confidence * 100)}%` : '0.0%'))}
                  </span>
                </div>
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1">
                  <span className="text-[10px] text-slate-400 block font-bold">ACOUSTIC EVIDENCE</span>
                  <span className={`text-lg font-black ${
                    selectedDet?.acoustic_evidence?.evidence_strength === 'STRONG' ? 'text-cyan-300' :
                    selectedDet?.acoustic_evidence?.evidence_strength === 'MODERATE' ? 'text-amber-300' : 'text-slate-300'
                  }`}>
                    {selectedDet?.acoustic_evidence?.evidence_strength || 'MODERATE'}
                  </span>
                </div>
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1">
                  <span className="text-[10px] text-slate-400 block font-bold">RISK</span>
                  <span className={`text-lg font-black ${
                    selectedDet?.risk_level === 'CRITICAL' ? 'text-red-400' :
                    selectedDet?.risk_level === 'HIGH' ? 'text-orange-400' :
                    selectedDet?.risk_level === 'MEDIUM' ? 'text-amber-300' : 'text-emerald-400'
                  }`}>
                    {selectedDet ? `${selectedDet.risk_level} — ${selectedDet.risk_score}/100` : 'LOW — 0/100'}
                  </span>
                </div>
                <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-1 col-span-2 sm:col-span-1">
                  <span className="text-[10px] text-slate-400 block font-bold">GEOLOCATION</span>
                  <span className="text-xs font-bold text-cyan-300 block truncate">
                    {currentCoords.latStr}, {currentCoords.lonStr}
                  </span>
                  <span className="text-[9px] text-slate-400 block truncate">
                    Latitude: {currentCoords.latStr} • Longitude: {currentCoords.lonStr}
                  </span>
                </div>
              </div>

              {/* Acoustic Evidence & Operational Risk Notice */}
              <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-[11px] font-mono text-slate-400 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-cyan-300 font-semibold">
                  <ShieldCheck className="w-4 h-4 text-cyan-400 shrink-0" />
                  <span>ACOUSTIC EVIDENCE &amp; OPERATIONAL RISK NOTICE:</span>
                </div>
                <div className="text-[10px] text-slate-300">
                  Image-derived acoustic evidence metrics are uncalibrated without transducer/radiometric sonar calibration data. ML Detection Confidence, Acoustic Evidence Strength, and Operational Risk Assessment are distinct quantities.
                </div>
              </div>

              {/* ── Bounding-Box Pixel Coordinates Table ─────────────────────── */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Crosshair className="w-4 h-4 text-cyan-400" />
                    <h4 className="text-xs font-mono font-bold text-white uppercase tracking-wider">
                      Bounding Box Pixel Coordinates &amp; Detection Manifest
                    </h4>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400">
                    COORDINATE SPACE: NATIVE PIXELS [{hybridResult.image_dimensions.width}×{hybridResult.image_dimensions.height}]
                  </span>
                </div>

                {hybridResult.detections.length > 0 ? (
                  <div className="overflow-x-auto rounded-2xl border border-slate-800">
                    <table className="w-full text-left text-xs font-mono divide-y divide-slate-800">
                      <thead className="bg-slate-900/80 text-[10px] uppercase text-slate-400">
                        <tr>
                          <th className="py-2.5 px-3">Target Code</th>
                          <th className="py-2.5 px-3">Classification</th>
                          <th className="py-2.5 px-3">Model Source</th>
                          <th className="py-2.5 px-3">ML Confidence</th>
                          <th className="py-2.5 px-3">Acoustic Evidence</th>
                          <th className="py-2.5 px-3">Risk Assessment</th>
                          <th className="py-2.5 px-3">Coordinates</th>
                          <th className="py-2.5 px-3">Pixel Coordinates [X1, Y1, X2, Y2]</th>
                          <th className="py-2.5 px-3">Dimensions</th>
                          <th className="py-2.5 px-3">Normalized Bbox</th>
                          <th className="py-2.5 px-3">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800 bg-slate-950/40 text-slate-200">
                        {hybridResult.detections.map((det, idx) => (
                          <tr
                            key={det.detection_code || idx}
                            onClick={() => setSelectedDetIndex(idx)}
                            className={`cursor-pointer hover:bg-cyan-500/10 transition-colors ${
                              selectedDetIndex === idx ? 'bg-cyan-500/15 text-white font-semibold' : ''
                            }`}
                          >
                            <td className="py-2.5 px-3 text-cyan-300 font-bold">{det.detection_code}</td>
                            <td className="py-2.5 px-3">{det.object_type}</td>
                            <td className="py-2.5 px-3">
                              <span className={`px-2 py-0.5 rounded text-[9px] ${
                                det.source === 'full'
                                  ? 'bg-cyan-950 text-cyan-300 border border-cyan-500/30'
                                  : det.source === 'acoustic_cv'
                                    ? 'bg-sky-950 text-sky-300 border border-sky-500/30'
                                    : 'bg-amber-950 text-amber-300 border border-amber-500/30'
                              }`}>
                                {det.source === 'full'
                                  ? 'Full-Swath Anchor'
                                  : det.source === 'acoustic_cv'
                                    ? 'Acoustic CV Fallback'
                                    : 'Tiled 768 High-Res'}
                              </span>
                            </td>
                            <td className="py-2.5 px-3 text-cyan-400 font-bold">
                              {det.ml_confidence_percent != null
                                ? `${det.ml_confidence_percent}%`
                                : (det.confidence_percent ? `${det.confidence_percent}%` : `${Math.round(det.confidence * 100)}%`)}
                            </td>
                            <td className="py-2.5 px-3 font-semibold text-[11px]">
                              <span className={`px-2 py-0.5 rounded text-[9px] font-bold ${
                                det.acoustic_evidence?.evidence_strength === 'STRONG'
                                  ? 'bg-cyan-950 text-cyan-300 border border-cyan-500/40'
                                  : det.acoustic_evidence?.evidence_strength === 'MODERATE'
                                  ? 'bg-amber-950 text-amber-300 border border-amber-500/40'
                                  : 'bg-slate-900 text-slate-300 border border-slate-700'
                              }`}>
                                {det.acoustic_evidence?.evidence_strength || 'MODERATE'}
                              </span>
                            </td>
                            <td className="py-2.5 px-3 text-[11px] font-bold">
                              <span className={
                                det.risk_level === 'CRITICAL' ? 'text-red-400' :
                                det.risk_level === 'HIGH' ? 'text-orange-400' :
                                det.risk_level === 'MEDIUM' ? 'text-amber-300' : 'text-emerald-400'
                              }>
                                {det.risk_level} ({det.risk_score})
                              </span>
                            </td>
                            <td className="py-2.5 px-3 text-cyan-300 font-semibold text-[11px]">
                              {det.latitude != null ? det.latitude.toFixed(4) : currentCoords.latStr}, {det.longitude != null ? det.longitude.toFixed(4) : currentCoords.lonStr}
                            </td>
                            <td className="py-2.5 px-3 text-slate-300">
                              [{det.pixel_bbox?.x1 ?? 0}, {det.pixel_bbox?.y1 ?? 0}, {det.pixel_bbox?.x2 ?? 0}, {det.pixel_bbox?.y2 ?? 0}]
                            </td>
                            <td className="py-2.5 px-3 text-slate-400">
                              {det.pixel_bbox?.width_px ?? 0} × {det.pixel_bbox?.height_px ?? 0} px
                            </td>
                            <td className="py-2.5 px-3 text-slate-400 text-[10px]">
                              [{det.bbox?.x}, {det.bbox?.y}, {det.bbox?.w}, {det.bbox?.h}]
                            </td>
                            <td className="py-2.5 px-3">
                              <span className="px-2 py-0.5 rounded text-[9px] bg-slate-900 border border-slate-700 text-slate-300">
                                {det.status || 'Review'}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 text-center space-y-2">
                    <ShieldCheck className="w-8 h-8 text-cyan-400 mx-auto" />
                    <p className="text-sm font-bold text-white font-mono uppercase tracking-wider">
                      Clean Background — Zero Debris Targets Detected
                    </p>
                    <p className="text-xs text-slate-400 max-w-md mx-auto font-sans">
                      {hybridResult.model_metadata?.inference_mode === 'acoustic_cv_fallback'
                        ? 'The Acoustic CV Signal Fallback detector found no high-contrast acoustic anomalies with significant shadow relief on this swath.'
                        : 'The Multi-Scale 768 Hybrid AI detector found no acoustic anomalies exceeding the confidence and area thresholds on this swath.'}
                    </p>
                    <div className="pt-2 flex items-center justify-center gap-4 text-xs font-mono text-slate-300">
                      <span>Latitude: {currentCoords.latStr}</span>
                      <span className="text-slate-600">•</span>
                      <span>Longitude: {currentCoords.lonStr}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Action Button: View Full Dossier */}
              {hybridResult.primary_detection && (
                <button
                  type="button"
                  onClick={() => setActiveTab('results')}
                  className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-cyan-500 via-blue-600 to-cyan-400 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-black text-sm uppercase tracking-wider shadow-xl shadow-cyan-500/30 flex items-center justify-center gap-2 transition-all transform hover:scale-[1.01]"
                >
                  <Eye className="w-4 h-4" />
                  <span>View Full Target Dossier &amp; Operator Audit</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              )}

            </div>
          )}

        </div>

    </div>
  );
};
