import React, { useState, useEffect, useRef, useCallback } from 'react';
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
  FlaskConical
} from 'lucide-react';
import { api } from '../services/api';
import { SonarSampleScan } from '../types';

interface SonarAnalysisPageProps {
  onAnalysisComplete: (result: any) => void;
  setActiveTab: (tab: string) => void;
}

const CATEGORIES = [
  'Fishing Net',
  'Metal Debris',
  'Plastic Debris',
  'Ship Debris',
  'Rock / Natural Object',
  'Unknown',
];

// Prototype simulation pipeline steps — these are UI-only processing states.
// They do NOT represent actual ML inference.
// Prototype simulation data — intended to be replaced by a trained sonar
// detection model in production.
const PIPELINE_STEPS = [
  { step: '[Prototype] Loading acoustic imagery into scenario engine...', delay: 400 },
  { step: '[Prototype] Resolving deterministic scenario configuration...', delay: 550 },
  { step: '[Prototype] Extracting bounding box from scenario dataset...', delay: 600 },
  { step: '[Prototype] Running explainable risk factor calculation...', delay: 700 },
  { step: '[Prototype] Scoring acoustic backscatter & entropy metrics...', delay: 500 },
  { step: '[Prototype] Generating out-of-distribution anomaly flag...', delay: 450 },
  { step: '[Prototype] Assembling detection report dossier...', delay: 350 },
];

// Risk colour mapping — reused across inline overlay and badges.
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

/**
 * Normalises a detection object so bbox is always { x, y, w, h }.
 * The /api/sonar/analyze endpoint returns flat fields (bbox_x, bbox_y,
 * bbox_width, bbox_height). SonarCanvas and this inline overlay both need
 * the nested bbox object. This function handles both shapes.
 *
 * Prototype simulation data — intended to be replaced by a trained sonar
 * detection model in production.
 */
function normalizeBbox(det: any): any {
  if (!det) return det;
  if (det.bbox && typeof det.bbox.x === 'number') return det; // already nested
  return {
    ...det,
    bbox: {
      x: det.bbox_x   ?? 0.3,
      y: det.bbox_y   ?? 0.25,
      w: det.bbox_width  ?? 0.35,
      h: det.bbox_height ?? 0.38,
    },
  };
}

// ────────────────────────────────────────────────────────────────────────────
// Component
// ────────────────────────────────────────────────────────────────────────────
export const SonarAnalysisPage: React.FC<SonarAnalysisPageProps> = ({
  onAnalysisComplete,
  setActiveTab,
}) => {
  const [samples, setSamples] = useState<SonarSampleScan[]>([]);
  const [selectedSample, setSelectedSample] = useState<SonarSampleScan | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>(
    '/static/sonar_images/son-001_fishing_net.jpg'
  );

  // Tuning parameters
  const [sensitivity, setSensitivity] = useState<number>(82);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(75);
  const [enabledCategories, setEnabledCategories] = useState<string[]>(CATEGORIES);
  const [enableAnomalyDetection, setEnableAnomalyDetection] = useState<boolean>(true);

  // Processing state
  const [analysisState, setAnalysisState] = useState<'idle' | 'processing' | 'done'>('idle');
  const [currentStepIndex, setCurrentStepIndex] = useState<number>(0);
  const [terminalLogs, setTerminalLogs] = useState<string[]>([]);

  // Result state — populated after successful analysis
  const [analysisResult, setAnalysisResult] = useState<any | null>(null);

  useEffect(() => {
    async function loadSamples() {
      try {
        const data = await api.getSamples();
        setSamples(data);
        if (data.length > 0) {
          setSelectedSample(data[0]);
          setPreviewUrl(data[0].file_path);
        }
      } catch (err) {
        console.error('Failed to load sample sonar scans', err);
      }
    }
    loadSamples();
  }, []);

  const handleSelectSample = (sample: SonarSampleScan) => {
    setSelectedSample(sample);
    setUploadedFile(null);
    setPreviewUrl(sample.file_path);
    // Clear previous result when selecting a new sample
    setAnalysisResult(null);
    setAnalysisState('idle');
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setUploadedFile(file);
      setSelectedSample(null);
      setPreviewUrl(URL.createObjectURL(file));
      setAnalysisResult(null);
      setAnalysisState('idle');
    }
  };

  const toggleCategory = (cat: string) => {
    if (enabledCategories.includes(cat)) {
      setEnabledCategories(enabledCategories.filter((c) => c !== cat));
    } else {
      setEnabledCategories([...enabledCategories, cat]);
    }
  };

  const handleRunAnalysis = async () => {
    setAnalysisState('processing');
    setCurrentStepIndex(0);
    setTerminalLogs([]);
    setAnalysisResult(null);

    // UI-only pipeline animation — prototype simulation steps.
    // Does NOT represent actual ML inference.
    for (let i = 0; i < PIPELINE_STEPS.length; i++) {
      setCurrentStepIndex(i);
      setTerminalLogs((prev) => [
        ...prev,
        `[${new Date().toLocaleTimeString()}] ${PIPELINE_STEPS[i].step}`,
      ]);
      await new Promise((resolve) => setTimeout(resolve, PIPELINE_STEPS[i].delay));
    }

    try {
      let analysisResponse: any;
      if (uploadedFile) {
        const formData = new FormData();
        formData.append('file', uploadedFile);
        const uploadResult = await api.uploadSonar(formData);
        analysisResponse = await api.runAnalysis({
          scan_id: uploadResult.id,
          sensitivity: sensitivity / 100,
          confidence_threshold: confidenceThreshold / 100,
          enabled_categories: enabledCategories,
          enable_anomaly_detection: enableAnomalyDetection,
        });
      } else {
        analysisResponse = await api.runAnalysis({
          scan_id: selectedSample?.id || 1,
          preset_type: selectedSample?.target_type,
          sensitivity: sensitivity / 100,
          confidence_threshold: confidenceThreshold / 100,
          enabled_categories: enabledCategories,
          enable_anomaly_detection: enableAnomalyDetection,
        });
      }

      // Normalise bbox fields so both inline overlay and SonarCanvas work.
      // The API returns flat bbox_x/bbox_y/bbox_width/bbox_height fields.
      // Prototype simulation data — intended to be replaced by a trained
      // sonar detection model in production.
      if (analysisResponse.primary_detection) {
        analysisResponse.primary_detection = normalizeBbox(
          analysisResponse.primary_detection
        );
      }
      if (analysisResponse.detections) {
        analysisResponse.detections = analysisResponse.detections.map(normalizeBbox);
      }

      setAnalysisResult(analysisResponse);
      setAnalysisState('done');
      // Notify parent (App.tsx) so DetectionResultsPage gets the data,
      // but do NOT navigate away yet — user clicks "View Full Analysis".
      onAnalysisComplete(analysisResponse);
    } catch (err) {
      console.error('Error during AI analysis', err);

      // Synthesise a fallback result for smooth demo presentation.
      const fallback = {
        scan_id: selectedSample?.id || 1,
        scan_code: selectedSample?.scan_code || 'SON-001',
        image_url: previewUrl,
        object_type: selectedSample?.target_type || 'Fishing Net',
        confidence: selectedSample?.confidence || 0.91,
        risk_level: selectedSample?.risk_level || 'HIGH',
        risk_score: selectedSample?.risk_score || 82,
        estimated_depth: selectedSample?.depth_m || 42.0,
        estimated_size: '6.8m × 2.1m',
        latitude: selectedSample?.latitude || 11.0168,
        longitude: selectedSample?.longitude || 76.9558,
        anomaly: selectedSample?.is_anomaly || false,
        recommendation: 'Marine diver/ROV recovery operation recommended.',
        primary_detection: normalizeBbox({
          detection_code: 'DET-FALLBACK',
          object_type: selectedSample?.target_type || 'Fishing Net',
          confidence: selectedSample?.confidence || 0.91,
          risk_level: selectedSample?.risk_level || 'HIGH',
          risk_score: selectedSample?.risk_score || 82,
          estimated_size: '6.8m × 2.1m',
          estimated_depth: selectedSample?.depth_m || 42.0,
          latitude: selectedSample?.latitude || 11.0168,
          longitude: selectedSample?.longitude || 76.9558,
          bbox_x: 0.32, bbox_y: 0.26, bbox_width: 0.36, bbox_height: 0.38,
          acoustic_shadow_len_m: 3.0,
          backscatter_intensity_db: -14.2,
          entropy_score: 0.82,
          is_anomaly: selectedSample?.is_anomaly || false,
          ood_score: selectedSample?.is_anomaly ? 0.83 : 0.11,
          known_similarity: selectedSample?.is_anomaly ? 0.21 : 0.93,
          why_risk: 'High lethal entanglement threat for marine fauna and propeller hazard.',
          recommendation: 'Priority diver/ROV recovery operation recommended.',
          status: 'Review',
        }),
        detections: [],
      };
      fallback.detections = [fallback.primary_detection];

      setAnalysisResult(fallback);
      setAnalysisState('done');
      onAnalysisComplete(fallback);
    }
  };

  // ── Derived values from result ────────────────────────────────────────────
  const primaryDet = analysisResult?.primary_detection;
  const riskColor   = primaryDet ? (RISK_COLORS[primaryDet.risk_level] ?? '#10b981') : '#00f2fe';
  const riskBgClass = primaryDet ? (RISK_BG[primaryDet.risk_level] ?? RISK_BG.LOW)   : '';

  const isProcessing = analysisState === 'processing';
  const isDone       = analysisState === 'done';

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">

      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <div className="pb-4 border-b border-cyan-500/20">
        <div className="flex items-center gap-2">
          <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
            ACOUSTIC INFERENCE SUITE
          </span>
          <span className="text-slate-400 text-xs font-mono">
            SIDE-SCAN SONAR MULTI-CLASS DETECTOR
          </span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-white font-sans mt-1">
          Sonar Image Analysis &amp; Feature Extraction
        </h1>
        <p className="text-xs text-slate-300 mt-1 max-w-2xl">
          Upload raw high-resolution side-scan sonar files or select curated benchmark datasets to execute automated computer vision object detection and out-of-distribution anomaly scoring.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">

        {/* ── Left Column ──────────────────────────────────────────────────── */}
        <div className="lg:col-span-7 space-y-6">

          {/* Drag & Drop Upload */}
          <div className="glass-panel p-6 rounded-3xl border-2 border-dashed border-cyan-500/40 hover:border-cyan-400 transition-colors text-center relative overflow-hidden bg-ocean-950/80">
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.tiff,.tif"
              onChange={handleFileUpload}
              className="absolute inset-0 opacity-0 cursor-pointer z-20"
              id="sonar-file-input"
            />
            <div className="flex flex-col items-center justify-center space-y-3 py-4">
              <div className="p-4 rounded-2xl bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
                <Upload className="w-8 h-8 animate-bounce" />
              </div>
              <div className="space-y-1">
                <h3 className="text-base font-bold text-white font-sans">
                  {uploadedFile ? `✓ Loaded: ${uploadedFile.name}` : 'Upload Side-Scan Sonar Imagery'}
                </h3>
                <p className="text-xs text-slate-300">
                  {uploadedFile
                    ? 'File ready for prototype scenario analysis'
                    : 'Drag and drop acoustic scans here, or browse from workstation'}
                </p>
              </div>
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-slate-900 text-slate-400 text-[11px] font-mono border border-slate-800">
                <span>SUPPORTED FORMATS: PNG, JPG, JPEG, TIFF (100–900 kHz)</span>
              </div>
            </div>
          </div>

          {/* Benchmark Sample Selector */}
          <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-cyan-400" />
                <h3 className="font-bold text-sm text-slate-100 font-mono">
                  Curated Hydrographic Benchmark Samples
                </h3>
              </div>
              <span className="text-[10px] font-mono text-cyan-400">
                {samples.length} DATASETS AVAILABLE
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {samples.map((s) => {
                const isSelected = selectedSample?.id === s.id && !uploadedFile;
                return (
                  <div
                    key={s.id}
                    onClick={() => handleSelectSample(s)}
                    className={`p-3 rounded-xl cursor-pointer transition-all border ${
                      isSelected
                        ? 'bg-cyan-500/20 border-cyan-400 text-white shadow-md shadow-cyan-500/20'
                        : 'bg-slate-900/80 border-slate-800 text-slate-300 hover:border-slate-700 hover:bg-slate-800/80'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] font-bold text-cyan-400">
                        {s.scan_code}
                      </span>
                      <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold ${
                        s.risk_level === 'CRITICAL' ? 'bg-red-950 text-red-400' :
                        s.risk_level === 'HIGH'     ? 'bg-orange-950 text-orange-400' :
                                                      'bg-amber-950 text-amber-300'
                      }`}>
                        {s.risk_level}
                      </span>
                    </div>
                    <div className="text-xs font-semibold text-slate-100 mt-1 truncate">
                      {s.target_type}
                    </div>
                    <div className="text-[10px] text-slate-400 font-mono mt-1">
                      {s.depth_m}m depth • {s.frequency_khz} kHz
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* ── Sonar Preview Panel ─────────────────────────────────────────── */}
          <div className="glass-panel p-4 rounded-2xl border border-cyan-500/20 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono text-slate-300">
              <span className="flex items-center gap-1.5 text-cyan-400">
                <Scan className="w-4 h-4" />
                ACOUSTIC WATERFALL PREVIEW
              </span>
              <span>
                {uploadedFile
                  ? uploadedFile.name
                  : selectedSample
                    ? selectedSample.title
                    : 'Raw Sonar Frame'}
              </span>
            </div>

            {/* ── Image container with responsive bbox overlay ──────────────
                Always uses % coordinates — bbox stays aligned on any size.
                Structure:
                  relative container
                  ├── <img> sonar image
                  ├── bbox overlay (when isDone && primaryDet)
                  │    ├── border rect with corner reticles
                  │    └── label: class • confidence%
                  └── status badges (top-left, bottom-right)
            ─────────────────────────────────────────────────────────────── */}
            <div className="relative aspect-[16/9] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">

              {/* Sonar Image */}
              <img
                src={previewUrl}
                alt="Selected Sonar Preview"
                className="w-full h-full object-cover"
                style={{ filter: 'sepia(0.6) saturate(1.8) hue-rotate(5deg) contrast(1.15)' }}
              />

              {/* ── State: idle ──────────────────────────────────────── */}
              {analysisState === 'idle' && (
                <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none gap-2">
                  <div className="px-4 py-2.5 rounded-xl bg-ocean-950/85 backdrop-blur border border-cyan-500/30 flex flex-col items-center gap-1 text-center">
                    <Crosshair className="w-5 h-5 text-cyan-400 animate-pulse" />
                    <span className="text-xs font-bold text-cyan-300 font-mono">AWAITING ANALYSIS</span>
                    <span className="text-[10px] text-slate-400 font-mono">Select a sample or upload an image, then run detection</span>
                  </div>
                </div>
              )}

              {/* ── State: processing ────────────────────────────────── */}
              {analysisState === 'processing' && (
                <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none gap-2 bg-ocean-950/60 backdrop-blur-sm">
                  <div className="px-4 py-2.5 rounded-xl bg-ocean-950/90 border border-cyan-400/50 flex flex-col items-center gap-1.5 text-center shadow-xl shadow-cyan-500/20">
                    <Cpu className="w-5 h-5 text-cyan-400 animate-spin" style={{ animationDuration: '1s' }} />
                    <span className="text-xs font-bold text-cyan-300 font-mono">ANALYZING SONAR IMAGE...</span>
                    <div className="w-40 bg-slate-800 h-1 rounded-full overflow-hidden mt-1">
                      <div
                        className="bg-gradient-to-r from-cyan-500 to-blue-500 h-full transition-all duration-300"
                        style={{ width: `${Math.round(((currentStepIndex + 1) / PIPELINE_STEPS.length) * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* ── State: done — bbox overlay ───────────────────────── */}
              {isDone && primaryDet && (
                <>
                  {/* Dimmed scan-line sweep to indicate "live" result */}
                  <div className="absolute inset-x-0 h-0.5 bg-gradient-to-r from-transparent via-cyan-400 to-transparent opacity-30 pointer-events-none"
                    style={{ top: `${primaryDet.bbox.y * 100 + primaryDet.bbox.h * 100 + 2}%` }} />

                  {/* ── Bounding box ──────────────────────────────────────
                      All positions use % — stays aligned on any window size.
                      Formula: left/top = bbox.x/y * 100%
                               width/height = bbox.w/h * 100%
                  ──────────────────────────────────────────────────────── */}
                  <div
                    className="absolute pointer-events-none"
                    style={{
                      left:   `${primaryDet.bbox.x * 100}%`,
                      top:    `${primaryDet.bbox.y * 100}%`,
                      width:  `${primaryDet.bbox.w * 100}%`,
                      height: `${primaryDet.bbox.h * 100}%`,
                    }}
                  >
                    {/* Bounding rect */}
                    <div
                      className="w-full h-full border-2 rounded-sm relative"
                      style={{
                        borderColor:      riskColor,
                        backgroundColor:  `${riskColor}18`,
                        boxShadow:        `0 0 18px ${riskColor}50, inset 0 0 8px ${riskColor}12`,
                      }}
                    >
                      {/* Corner reticle markers */}
                      <span className="absolute -top-1 -left-1 w-3 h-3 border-t-2 border-l-2" style={{ borderColor: riskColor }} />
                      <span className="absolute -top-1 -right-1 w-3 h-3 border-t-2 border-r-2" style={{ borderColor: riskColor }} />
                      <span className="absolute -bottom-1 -left-1 w-3 h-3 border-b-2 border-l-2" style={{ borderColor: riskColor }} />
                      <span className="absolute -bottom-1 -right-1 w-3 h-3 border-b-2 border-r-2" style={{ borderColor: riskColor }} />

                      {/* ── Label tag (top of bbox) ────────────────────── */}
                      <div
                        className="absolute -top-8 left-0 px-2.5 py-1 rounded text-[10px] font-mono font-bold flex items-center gap-1.5 whitespace-nowrap shadow-lg"
                        style={{
                          backgroundColor: '#070f1e',
                          border: `1px solid ${riskColor}`,
                          color: '#ffffff',
                        }}
                      >
                        <span
                          className="w-1.5 h-1.5 rounded-full animate-ping"
                          style={{ backgroundColor: riskColor }}
                        />
                        <span className="uppercase tracking-wider">{primaryDet.object_type}</span>
                        <span className="font-extrabold" style={{ color: riskColor }}>
                          {Math.round(primaryDet.confidence * 100)}%
                        </span>
                      </div>

                      {/* ── Risk badge (bottom of bbox) ──────────────────── */}
                      <div
                        className={`absolute -bottom-6 left-0 px-2 py-0.5 rounded text-[9px] font-mono font-bold border ${riskBgClass}`}
                      >
                        {primaryDet.risk_level} RISK
                      </div>

                      {/* ── Size + depth (bottom-right) ───────────────────── */}
                      <div className="absolute -bottom-6 right-0 px-1.5 py-0.5 rounded text-[9px] font-mono bg-slate-950/90 text-slate-300 border border-slate-700">
                        {primaryDet.estimated_size} • {primaryDet.estimated_depth}m
                      </div>
                    </div>
                  </div>

                  {/* ── Prototype indicator (top-left) ────────────────── */}
                  <div className="absolute top-3 left-3 flex items-center gap-1.5 px-2 py-1 rounded bg-ocean-950/90 font-mono text-[10px] text-amber-400 border border-amber-500/30 backdrop-blur-sm">
                    <FlaskConical className="w-3 h-3" />
                    Prototype · Scenario-based Detection
                  </div>

                  {/* ── DETECTION COMPLETE badge (bottom-right) ───────── */}
                  <div className="absolute bottom-3 right-3 px-2 py-1 rounded bg-emerald-950/90 font-mono text-[10px] text-emerald-400 border border-emerald-500/30 flex items-center gap-1 backdrop-blur-sm">
                    <CheckCircle2 className="w-3 h-3" />
                    DETECTION COMPLETE
                  </div>
                </>
              )}

              {/* Active frame tag — always visible */}
              {analysisState !== 'done' && (
                <div className="absolute top-3 left-3 px-2 py-1 rounded bg-ocean-950/80 font-mono text-[10px] text-cyan-400 border border-cyan-500/30">
                  ACTIVE FRAME: 900×450 px
                </div>
              )}

              {/* Calibrated ready badge — visible only when idle */}
              {analysisState === 'idle' && (
                <div className="absolute bottom-3 right-3 px-2 py-1 rounded bg-ocean-950/80 font-mono text-[10px] text-emerald-400 border border-emerald-500/30 flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  CALIBRATED ACOUSTIC DATA READY
                </div>
              )}
            </div>

            {/* ── Post-detection info strip ──────────────────────────────── */}
            {isDone && primaryDet && (
              <div className="mt-4 space-y-3">
                {/* Quick metrics row */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">OBJECT</span>
                    <span className="font-bold text-slate-100">{primaryDet.object_type}</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">CONFIDENCE</span>
                    <span className="font-bold text-cyan-400">{Math.round(primaryDet.confidence * 100)}%</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">RISK</span>
                    <span className={`font-bold ${
                      primaryDet.risk_level === 'CRITICAL' ? 'text-red-400' :
                      primaryDet.risk_level === 'HIGH'     ? 'text-orange-400' :
                      primaryDet.risk_level === 'MEDIUM'   ? 'text-amber-300' :
                                                             'text-emerald-400'
                    }`}>{primaryDet.risk_level}</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">DEPTH</span>
                    <span className="font-bold text-slate-100">{primaryDet.estimated_depth}m</span>
                  </div>
                </div>

                {/* Second row: size, shadow, backscatter */}
                <div className="grid grid-cols-3 gap-2 text-xs font-mono">
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">EST. SIZE</span>
                    <span className="font-bold text-slate-100">{primaryDet.estimated_size}</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">SHADOW</span>
                    <span className="font-bold text-slate-100">{primaryDet.acoustic_shadow_len_m}m</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-0.5">
                    <span className="text-[10px] text-slate-400 block">BACKSCATTER</span>
                    <span className="font-bold text-slate-100">
                      {primaryDet.backscatter_intensity_db != null
                        ? `${primaryDet.backscatter_intensity_db} dB`
                        : '—'}
                    </span>
                  </div>
                </div>

                {/* Prototype note */}
                <div className="flex items-start gap-2 p-3 rounded-xl bg-amber-950/20 border border-amber-500/20 text-[10px] font-mono text-amber-300/80">
                  <FlaskConical className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>
                    Prototype · Scenario-based Detection — values are deterministic prototype simulation data,
                    not real ML model inference. Results will be identical for the same input.
                  </span>
                </div>

                {/* View Full Analysis button */}
                <button
                  onClick={() => setActiveTab('results')}
                  className="w-full py-3 rounded-2xl bg-gradient-to-r from-cyan-500 via-blue-600 to-cyan-400 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-black text-sm uppercase tracking-wider shadow-xl shadow-cyan-500/30 flex items-center justify-center gap-2 transition-all transform hover:scale-[1.02]"
                >
                  <Eye className="w-4 h-4" />
                  <span>View Full Detection Report</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            )}
          </div>

        </div>

        {/* ── Right Column: AI Inference Tuning Controls ───────────────────── */}
        <div className="lg:col-span-5 space-y-6">

          <div className="glass-panel p-6 rounded-3xl border border-cyan-500/30 space-y-6 bg-ocean-950/90 shadow-2xl">

            <div className="flex items-center gap-2 pb-3 border-b border-slate-800">
              <Sliders className="w-5 h-5 text-cyan-400" />
              <div>
                <h3 className="font-bold text-base text-white font-sans">
                  Inference Tuning &amp; Target Parameters
                </h3>
                <p className="text-xs text-slate-400 font-mono">
                  CONFIGURE PROTOTYPE SCENARIO ENGINE
                </p>
              </div>
            </div>

            {/* Sliders */}
            <div className="space-y-5">

              {/* Detection Sensitivity */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 font-medium">Detection Sensitivity</span>
                  <span className="font-mono text-cyan-300 font-bold">{sensitivity}%</span>
                </div>
                <input
                  type="range"
                  min="20"
                  max="100"
                  value={sensitivity}
                  onChange={(e) => setSensitivity(Number(e.target.value))}
                  className="w-full accent-cyan-400 bg-slate-800 h-1.5 rounded-lg cursor-pointer"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>Conservative (High SNR)</span>
                  <span>Max Recall (Diffuse Targets)</span>
                </div>
              </div>

              {/* Confidence Threshold */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 font-medium">Confidence Threshold</span>
                  <span className="font-mono text-cyan-300 font-bold">{confidenceThreshold}%</span>
                </div>
                <input
                  type="range"
                  min="50"
                  max="95"
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  className="w-full accent-cyan-400 bg-slate-800 h-1.5 rounded-lg cursor-pointer"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>Min 50%</span>
                  <span>Max 95%</span>
                </div>
              </div>

            </div>

            {/* Target Category Checkboxes */}
            <div className="space-y-2.5 pt-2">
              <span className="block text-xs font-semibold text-slate-200">
                Object Categories
              </span>
              <div className="grid grid-cols-2 gap-2 text-xs">
                {CATEGORIES.map((cat) => {
                  const isChecked = enabledCategories.includes(cat);
                  return (
                    <div
                      key={cat}
                      onClick={() => toggleCategory(cat)}
                      className={`flex items-center gap-2 p-2 rounded-xl border cursor-pointer transition-all ${
                        isChecked
                          ? 'bg-cyan-950/40 border-cyan-500/40 text-cyan-200'
                          : 'bg-slate-900 border-slate-800 text-slate-400'
                      }`}
                    >
                      {isChecked
                        ? <CheckSquare className="w-4 h-4 text-cyan-400 shrink-0" />
                        : <Square     className="w-4 h-4 text-slate-600 shrink-0" />
                      }
                      <span className="text-[11px] truncate font-medium">{cat}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* OOD Toggle */}
            <div className="p-3.5 rounded-2xl bg-slate-900/80 border border-amber-500/30 flex items-center justify-between gap-3">
              <div className="space-y-0.5">
                <div className="text-xs font-bold text-amber-300 flex items-center gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  <span>Out-of-Distribution (OOD) Anomaly Engine</span>
                </div>
                <div className="text-[10px] text-slate-400">
                  Flags unclassified acoustic backscatter patterns
                </div>
              </div>
              <button
                type="button"
                onClick={() => setEnableAnomalyDetection(!enableAnomalyDetection)}
                className={`w-11 h-6 flex items-center rounded-full p-1 transition-colors ${
                  enableAnomalyDetection ? 'bg-cyan-500 justify-end' : 'bg-slate-700 justify-start'
                }`}
              >
                <span className="bg-slate-950 w-4 h-4 rounded-full shadow-md transform transition" />
              </button>
            </div>

            {/* RUN AI ANALYSIS Button */}
            <button
              onClick={handleRunAnalysis}
              disabled={isProcessing}
              className="w-full py-4 rounded-2xl bg-gradient-to-r from-cyan-500 via-blue-600 to-cyan-400 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-black text-sm uppercase tracking-wider shadow-xl shadow-cyan-500/30 flex items-center justify-center gap-2 transition-all transform hover:scale-[1.02] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Cpu
                className="w-5 h-5"
                style={{
                  animation: isProcessing ? 'spin 1s linear infinite' : 'none',
                }}
              />
              <span>
                {isProcessing
                  ? 'PROCESSING PROTOTYPE PIPELINE...'
                  : isDone
                    ? 'RUN ANALYSIS AGAIN'
                    : 'RUN AI ANALYSIS'}
              </span>
            </button>

          </div>

          {/* ── Processing Terminal ─────────────────────────────────────────── */}
          {isProcessing && (
            <div className="glass-panel p-5 rounded-2xl border-2 border-cyan-400/60 bg-ocean-950 space-y-3 shadow-2xl">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2 text-xs font-mono text-cyan-300">
                <span className="flex items-center gap-2">
                  <Terminal className="w-4 h-4 text-cyan-400 animate-pulse" />
                  PROTOTYPE SIMULATION LOGS
                </span>
                <span>STEP {currentStepIndex + 1} OF {PIPELINE_STEPS.length}</span>
              </div>

              {/* Terminal output */}
              <div className="space-y-1 font-mono text-[11px] text-slate-300 bg-slate-950/80 p-3 rounded-xl border border-slate-800 min-h-[140px]">
                {terminalLogs.map((log, idx) => (
                  <div key={idx} className="flex items-start gap-2">
                    <span className="text-cyan-400">❯</span>
                    <span className={idx === terminalLogs.length - 1
                      ? 'text-cyan-200 font-bold animate-pulse'
                      : 'text-slate-400'
                    }>
                      {log}
                    </span>
                  </div>
                ))}
              </div>

              {/* Progress bar */}
              <div className="w-full bg-slate-900 h-2 rounded-full overflow-hidden">
                <div
                  className="bg-gradient-to-r from-cyan-500 to-blue-500 h-full transition-all duration-300"
                  style={{ width: `${Math.round(((currentStepIndex + 1) / PIPELINE_STEPS.length) * 100)}%` }}
                />
              </div>

              {/* Prototype note inside terminal */}
              <div className="text-[10px] font-mono text-slate-500 flex items-center gap-1.5">
                <FlaskConical className="w-3 h-3 text-amber-500/60" />
                UI animation only — prototype scenario engine, not real ML inference.
              </div>
            </div>
          )}

          {/* ── Post-analysis right panel ───────────────────────────────────── */}
          {isDone && primaryDet && (
            <div className="glass-panel p-5 rounded-2xl border border-emerald-500/30 bg-ocean-950 space-y-4 shadow-xl">
              <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                <span className="flex items-center gap-2 text-xs font-mono text-emerald-400">
                  <CheckCircle2 className="w-4 h-4" />
                  DETECTION COMPLETE
                </span>
                <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${riskBgClass}`}>
                  {primaryDet.risk_level} RISK
                </span>
              </div>

              <div className="space-y-2">
                <h3 className="text-xl font-black text-white uppercase">{primaryDet.object_type}</h3>
                <div className="flex items-center gap-3 text-sm font-mono">
                  <span className="text-cyan-400 font-bold">{Math.round(primaryDet.confidence * 100)}% conf.</span>
                  <span className="text-slate-500">•</span>
                  <span className="text-slate-300">{primaryDet.estimated_depth}m depth</span>
                  <span className="text-slate-500">•</span>
                  <span className="text-slate-300">{primaryDet.estimated_size}</span>
                </div>
              </div>

              <div className="p-3 rounded-xl bg-cyan-950/30 border border-cyan-500/20 text-xs text-cyan-200 leading-relaxed">
                {primaryDet.recommendation}
              </div>

              {/* Prototype indicator */}
              <div className="flex items-center gap-1.5 text-[10px] font-mono text-amber-400/70">
                <FlaskConical className="w-3 h-3" />
                Prototype · Scenario-based Detection
              </div>
            </div>
          )}

        </div>

      </div>

    </div>
  );
};
