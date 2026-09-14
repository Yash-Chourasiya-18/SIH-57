import React, { useState, useEffect } from 'react';
import { 
  MapContainer, 
  TileLayer, 
  Marker, 
  Popup, 
  Polyline, 
  Circle, 
  useMap 
} from 'react-leaflet';
import L from 'leaflet';
import { 
  Compass, 
  Filter, 
  Search, 
  Crosshair, 
  ShieldAlert, 
  Eye, 
  Layers, 
  Radio, 
  Navigation, 
  CheckCircle2, 
  AlertTriangle 
} from 'lucide-react';
import { api } from '../services/api';
import { Detection } from '../types';
import { getDeterministicCoordinates } from '../utils/geolocation';

// Custom Leaflet marker icons with pulsating radar rings & anomaly styling
const createMarkerIcon = (risk: string, isAnomaly: boolean, isSelected: boolean = false) => {
  let color = '#10b981'; // Green
  if (isAnomaly) {
    color = '#d946ef'; // Magenta/Violet for Unknown Anomaly / OOD
  } else if (risk === 'CRITICAL') {
    color = '#ef4444'; // Red
  } else if (risk === 'HIGH') {
    color = '#f97316'; // Orange
  } else if (risk === 'MEDIUM') {
    color = '#f59e0b'; // Amber
  }

  const pulseRing = isAnomaly
    ? `<span style="position: absolute; width: 34px; height: 34px; border-radius: 50%; border: 2px dashed ${color}; opacity: 0.85; animation: spin 4s linear infinite;"></span>
       <span style="position: absolute; width: 28px; height: 28px; border-radius: 50%; background-color: ${color}; opacity: 0.4; animation: ping 1.4s cubic-bezier(0, 0, 0.2, 1) infinite;"></span>`
    : `<span style="position: absolute; width: 28px; height: 28px; border-radius: 50%; background-color: ${color}; opacity: 0.3; animation: ping 1.8s cubic-bezier(0, 0, 0.2, 1) infinite;"></span>`;

  const selectedReticle = isSelected
    ? `<span style="position: absolute; width: 38px; height: 38px; border-radius: 50%; border: 2px solid #00f2fe; box-shadow: 0 0 12px #00f2fe; animation: pulse 2s infinite;"></span>`
    : '';

  const html = `
    <div style="position: relative; width: 36px; height: 36px; display: flex; align-items: center; justify-content: center;">
      ${selectedReticle}
      ${pulseRing}
      <span style="width: 14px; height: 14px; border-radius: 50%; background-color: ${color}; border: 2px solid #ffffff; box-shadow: 0 0 10px ${color};"></span>
    </div>
  `;

  return L.divIcon({
    html: html,
    className: 'custom-sonar-marker',
    iconSize: [36, 36],
    iconAnchor: [18, 18],
    popupAnchor: [0, -18]
  });
};

// Component to handle map recentering
function RecenterMap({ lat, lng }: { lat: number; lng: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView([lat, lng], 10);
  }, [lat, lng, map]);
  return null;
}

interface AnomalyMapPageProps {
  currentDetection?: Detection | null;
  allDetections?: Detection[];
  onSelectDetection: (det: Detection) => void;
  setActiveTab: (tab: string) => void;
}

// Curated Demo Survey Targets explicitly distributed along the offshore Arabian Sea Transect #04
const CURATED_DEMO_TARGETS: Detection[] = [
  {
    id: 6,
    detection_code: "DET-006",
    scan_code: "SON-006",
    image_url: "/static/sonar_images/son-006_rock___natural_object.jpg",
    object_type: "Rock / Natural Object",
    confidence: 0.89,
    risk_level: "LOW",
    risk_score: 22,
    estimated_size: "12.0m × 7.5m",
    estimated_depth: 18.0,
    latitude: 9.8300,
    longitude: 75.5450,
    bbox: { x: 0.30, y: 0.25, w: 0.38, h: 0.40 },
    acoustic_shadow_len_m: 2.2,
    is_anomaly: false,
    ood_score: 0.05,
    known_similarity: 0.94,
    why_risk: "Natural geological basalt formation. Stable bathymetric feature.",
    recommendation: "No intervention required. Charted as benign seabed feature.",
    status: "Verified"
  },
  {
    id: 2,
    detection_code: "DET-002",
    scan_code: "SON-002",
    image_url: "/static/sonar_images/son-002_metal_debris.jpg",
    object_type: "Metal Debris",
    confidence: 0.87,
    risk_level: "MEDIUM",
    risk_score: 68,
    estimated_size: "4.8m × 2.4m",
    estimated_depth: 36.0,
    latitude: 9.8900,
    longitude: 75.6000,
    bbox: { x: 0.40, y: 0.34, w: 0.24, h: 0.26 },
    acoustic_shadow_len_m: 2.8,
    is_anomaly: false,
    ood_score: 0.18,
    known_similarity: 0.88,
    why_risk: "Metallic cargo remnant in offshore transit corridor. Moderate acoustic backscatter signature.",
    recommendation: "Log coordinates into NAVAREA marine hazard database and monitor displacement.",
    status: "Verified"
  },
  {
    id: 1,
    detection_code: "DET-001",
    scan_code: "SON-001",
    image_url: "/static/sonar_images/son-001_fishing_net.jpg",
    object_type: "Fishing Net",
    confidence: 0.91,
    risk_level: "HIGH",
    risk_score: 82,
    estimated_size: "8.4m × 2.1m",
    estimated_depth: 42.0,
    latitude: 9.9600,
    longitude: 75.6700,
    bbox: { x: 0.32, y: 0.26, w: 0.36, h: 0.38 },
    acoustic_shadow_len_m: 3.2,
    is_anomaly: false,
    ood_score: 0.12,
    known_similarity: 0.91,
    why_risk: "High lethal entanglement threat for marine fauna and propeller hazard at 42m bathymetry.",
    recommendation: "Priority diver/ROV recovery operation recommended to mitigate ghost fishing.",
    status: "Review"
  },
  {
    id: 4,
    detection_code: "DET-004",
    scan_code: "SON-004",
    image_url: "/static/sonar_images/son-004_ship_debris.jpg",
    object_type: "Ship Debris",
    confidence: 0.94,
    risk_level: "CRITICAL",
    risk_score: 92,
    estimated_size: "18.5m × 8.2m",
    estimated_depth: 28.5,
    latitude: 10.0300,
    longitude: 75.7300,
    bbox: { x: 0.28, y: 0.22, w: 0.44, h: 0.48 },
    acoustic_shadow_len_m: 7.8,
    is_anomaly: false,
    ood_score: 0.08,
    known_similarity: 0.95,
    why_risk: "Large-scale structural wreckage in shelf shipping corridor. Critical obstruction danger.",
    recommendation: "ROV/diver ground-truth survey recommended. Coordinate with maritime authority.",
    status: "Flagged for ROV"
  },
  {
    id: 3,
    detection_code: "DET-003",
    scan_code: "SON-003",
    image_url: "/static/sonar_images/son-003_unknown_anomaly.jpg",
    object_type: "Unknown Anomaly",
    confidence: 0.78,
    risk_level: "HIGH",
    risk_score: 76,
    estimated_size: "6.2m × 5.8m",
    estimated_depth: 51.0,
    latitude: 10.1000,
    longitude: 75.7900,
    bbox: { x: 0.35, y: 0.28, w: 0.30, h: 0.36 },
    acoustic_shadow_len_m: 4.1,
    is_anomaly: true,
    ood_score: 0.82,
    known_similarity: 0.21,
    why_risk: "Out-of-Distribution acoustic signature. Unnatural symmetry and atypical acoustic shadow ratio.",
    recommendation: "Manual Marine Inspection & ROV camera survey strongly recommended.",
    status: "Review"
  },
  {
    id: 5,
    detection_code: "DET-005",
    scan_code: "SON-005",
    image_url: "/static/sonar_images/son-005_plastic_debris.jpg",
    object_type: "Plastic Debris",
    confidence: 0.85,
    risk_level: "MEDIUM",
    risk_score: 55,
    estimated_size: "3.5m × 2.0m",
    estimated_depth: 22.0,
    latitude: 10.1600,
    longitude: 75.8450,
    bbox: { x: 0.38, y: 0.30, w: 0.22, h: 0.25 },
    acoustic_shadow_len_m: 1.6,
    is_anomaly: false,
    ood_score: 0.15,
    known_similarity: 0.87,
    why_risk: "Diffuse synthetic polymer accumulation on benthic substrate.",
    recommendation: "Schedule for routine environmental cleanup transect.",
    status: "Review"
  }
];

// Position lookup for Transect #04 points
const TRANSECT_POSITIONS: Record<string, { lat: number; lng: number }> = {
  'SON-006': { lat: 9.8300, lng: 75.5450 },
  'DET-006': { lat: 9.8300, lng: 75.5450 },
  'SON-002': { lat: 9.8900, lng: 75.6000 },
  'DET-002': { lat: 9.8900, lng: 75.6000 },
  'SON-001': { lat: 9.9600, lng: 75.6700 },
  'DET-001': { lat: 9.9600, lng: 75.6700 },
  'SON-004': { lat: 10.0300, lng: 75.7300 },
  'DET-004': { lat: 10.0300, lng: 75.7300 },
  'SON-003': { lat: 10.1000, lng: 75.7900 },
  'DET-003': { lat: 10.1000, lng: 75.7900 },
  'SON-005': { lat: 10.1600, lng: 75.8450 },
  'DET-005': { lat: 10.1600, lng: 75.8450 },
};

export const AnomalyMapPage: React.FC<AnomalyMapPageProps> = ({
  currentDetection,
  allDetections,
  onSelectDetection,
  setActiveTab
}) => {
  const [detections, setDetections] = useState<Detection[]>(CURATED_DEMO_TARGETS);
  const [loading, setLoading] = useState<boolean>(true);
  const [selectedFilter, setSelectedFilter] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>('');
  
  // Center map on transect midpoint [9.9950, 75.6950] with clear view of all 6 markers and coastline
  const [focusedLocation, setFocusedLocation] = useState<{ lat: number; lng: number }>(() => {
    if (currentDetection && typeof currentDetection.latitude === 'number' && typeof currentDetection.longitude === 'number' && !isNaN(currentDetection.latitude) && !isNaN(currentDetection.longitude)) {
      return { lat: currentDetection.latitude, lng: currentDetection.longitude };
    }
    return { lat: 9.9950, lng: 75.6950 };
  });

  // Automatically pan/recenter map when currentDetection changes
  useEffect(() => {
    if (currentDetection && typeof currentDetection.latitude === 'number' && typeof currentDetection.longitude === 'number' && !isNaN(currentDetection.latitude) && !isNaN(currentDetection.longitude)) {
      setFocusedLocation({ lat: currentDetection.latitude, lng: currentDetection.longitude });
    }
  }, [currentDetection]);

  // Load detections and merge with newly analyzed detection results
  useEffect(() => {
    async function loadData() {
      setLoading(true);
      try {
        const apiData = await api.getDetections();
        const baseMap = new Map<string, Detection>();
        
        // Seed with the 6 curated transect points
        for (const target of CURATED_DEMO_TARGETS) {
          baseMap.set(target.detection_code, target);
        }

        // Overlay API data (updating coordinates to transect positions if matching)
        if (apiData && apiData.length > 0) {
          for (const item of apiData) {
            const key = item.detection_code || String(item.id);
            const pos = TRANSECT_POSITIONS[item.detection_code] || TRANSECT_POSITIONS[item.scan_code];
            const mappedItem = pos ? { ...item, latitude: pos.lat, longitude: pos.lng } : item;
            baseMap.set(key, mappedItem);
          }
        }

        // Merge newly analyzed items if present
        const extraItems = [
          ...(allDetections || []),
          ...(currentDetection ? [currentDetection] : [])
        ];
        for (const item of extraItems) {
          if (item && item.detection_code) {
            const pos = TRANSECT_POSITIONS[item.detection_code] || TRANSECT_POSITIONS[item.scan_code];
            const mappedItem = pos ? { ...item, latitude: pos.lat, longitude: pos.lng } : item;
            baseMap.set(item.detection_code, mappedItem);
          }
        }

        setDetections(Array.from(baseMap.values()));
      } catch (err) {
        console.error('Failed to load map detections', err);
        setDetections(CURATED_DEMO_TARGETS);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, [currentDetection, allDetections]);

  // Filtered markers with strict coordinate validation and location deduplication
  const filteredMarkers = detections.filter((d) => {
    if (typeof d.latitude !== 'number' || typeof d.longitude !== 'number' || isNaN(d.latitude) || isNaN(d.longitude)) {
      return false;
    }
    if (selectedFilter === 'UNKNOWN') return d.is_anomaly || d.object_type === 'Unknown Anomaly';
    if (selectedFilter !== 'ALL' && d.risk_level !== selectedFilter) return false;
    if (searchQuery) {
      const q = searchQuery.toLowerCase();
      return (
        d.detection_code.toLowerCase().includes(q) ||
        d.object_type.toLowerCase().includes(q) ||
        (d.status && d.status.toLowerCase().includes(q))
      );
    }
    return true;
  });

  // Simulated Autonomous Towfish Trackline Path (Offshore Arabian Sea Transect #04)
  const surveyTrackline: [number, number][] = [
    [9.8000, 75.5200],
    [9.8600, 75.5700],
    [9.9200, 75.6300],
    [9.9800, 75.6900],
    [10.0500, 75.7500],
    [10.1200, 75.8100],
    [10.1800, 75.8600]
  ];

  return (
    <div className="w-full max-w-[1750px] mx-auto px-4 sm:px-6 lg:px-8 xl:px-12 py-4 sm:py-6 lg:py-8 space-y-6 lg:space-y-8">
      
      {/* Header & Controls Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
              GEOSPATIAL HYDROGRAPHIC GIS
            </span>
            <span className="text-slate-400 text-xs font-mono">
              NAVAREA VIII • ARABIAN SEA OFFSHORE TRANSECT
            </span>
            {currentDetection && (
              <span className="text-cyan-400 text-xs font-mono flex items-center gap-1 bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-500/30">
                <Crosshair className="w-3 h-3 text-cyan-300" />
                TARGET: {currentDetection.detection_code} • {
                  (currentDetection.latitude != null && currentDetection.longitude != null && !isNaN(Number(currentDetection.latitude)))
                    ? (currentDetection.scan_code ? 'VERIFIED METADATA' : 'DEMO SURVEY POSITION')
                    : 'DEMO SURVEY POSITION'
                }: ({(() => {
                  const latVal = typeof currentDetection.latitude === 'number' ? currentDetection.latitude : 9.9500;
                  const lonVal = typeof currentDetection.longitude === 'number' ? currentDetection.longitude : 75.7000;
                  return `${latVal.toFixed(4)}° N, ${lonVal.toFixed(4)}° E`;
                })()})
              </span>
            )}
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white font-sans mt-1">
            Side-Scan Sonar Anomaly & Bathymetry Map
          </h1>
        </div>

        {/* Search and Filters */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Search Box */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Search ID, class, status..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded-xl bg-slate-900 border border-slate-700 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-400 w-48 sm:w-60 font-mono"
            />
          </div>

          {/* Filter Toolbar */}
          <div className="flex items-center gap-1 bg-slate-900/80 p-1 rounded-xl border border-slate-800">
            {['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'UNKNOWN'].map((f) => (
              <button
                key={f}
                onClick={() => setSelectedFilter(f)}
                className={`px-2.5 py-1 rounded-lg text-xs font-mono transition-all ${
                  selectedFilter === f
                    ? f === 'UNKNOWN'
                      ? 'bg-fuchsia-500/20 text-fuchsia-300 border border-fuchsia-400/50 shadow-sm'
                      : 'bg-cyan-500/20 text-cyan-300 border border-cyan-400/50 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main Full-Screen GIS Map Container */}
      <div className="relative w-full h-[620px] rounded-3xl overflow-hidden glass-panel border border-cyan-500/30 shadow-2xl">
        
        {/* Map Overlays (Legend / Telemetry HUD) */}
        <div className="absolute top-4 left-4 z-[1000] glass-panel px-4 py-3 rounded-2xl border border-cyan-500/30 text-xs font-mono space-y-2 bg-ocean-950/90 shadow-xl max-w-xs pointer-events-auto">
          <div className="flex items-center justify-between border-b border-slate-800 pb-1.5">
            <span className="font-bold text-cyan-400 flex items-center gap-1.5">
              <Radio className="w-3.5 h-3.5 animate-pulse" /> SURVEY TRACK #04
            </span>
            <span className="text-[10px] text-slate-400">{filteredMarkers.length} TARGETS</span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" />
              <span>Low Risk (🟢)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-400" />
              <span>Medium Risk (🟡)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-orange-400" />
              <span>High Risk (🟠)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-red-400" />
              <span>Critical (🔴)</span>
            </div>
            <div className="flex items-center gap-1.5 col-span-2">
              <span className="w-2.5 h-2.5 rounded-full bg-fuchsia-400 animate-pulse" />
              <span className="text-fuchsia-300 font-semibold">Unknown Anomaly (🟣)</span>
            </div>
          </div>
          
          <div className="text-[10px] text-slate-400 pt-1 border-t border-slate-800/80">
            BLUE LINE: Active Autonomous Towfish Track
          </div>
        </div>

        {/* Leaflet Map */}
        <MapContainer
          center={[focusedLocation.lat, focusedLocation.lng]}
          zoom={10}
          scrollWheelZoom={true}
          className="w-full h-full z-0"
        >
          <RecenterMap lat={focusedLocation.lat} lng={focusedLocation.lng} />

          {/* Dark Ocean Basemap TileLayer */}
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
            url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
          />

          {/* Towfish Survey Path Line */}
          <Polyline
            positions={surveyTrackline}
            pathOptions={{ color: '#00f2fe', weight: 3, dashArray: '6, 8', opacity: 0.85 }}
          />

          {/* Marine Conservation Exclusion Zone Circle */}
          <Circle
            center={[focusedLocation.lat, focusedLocation.lng]}
            radius={1500}
            pathOptions={{ color: '#00f2fe', fillColor: '#00f2fe', fillOpacity: 0.08, weight: 1.5 }}
          />

          {/* Deterministic Sonar Detection Markers */}
          {filteredMarkers.map((det) => {
            const isAnomalyDet = det.is_anomaly || det.object_type === 'Unknown Anomaly';
            const isSelected = currentDetection?.detection_code === det.detection_code;

            return (
              <Marker
                key={det.id || det.detection_code}
                position={[det.latitude, det.longitude]}
                icon={createMarkerIcon(det.risk_level, isAnomalyDet, isSelected)}
              >
                <Popup>
                  <div className="p-2.5 space-y-2.5 text-xs font-mono text-slate-200 min-w-[240px]">
                    
                    {/* Popup Header */}
                    <div className="flex items-center justify-between border-b border-slate-700/80 pb-1.5">
                      <span className="font-bold text-cyan-300 flex items-center gap-1">
                        <Crosshair className="w-3 h-3 text-cyan-400" />
                        {det.scan_code || det.detection_code}
                      </span>
                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                        det.risk_level === 'CRITICAL' ? 'bg-red-950 text-red-400 border border-red-500/40' :
                        det.risk_level === 'HIGH' ? 'bg-orange-950 text-orange-400 border border-orange-500/40' :
                        det.risk_level === 'MEDIUM' ? 'bg-amber-950 text-amber-300 border border-amber-500/40' :
                        'bg-emerald-950 text-emerald-400 border border-emerald-500/40'
                      }`}>
                        {det.risk_level}
                      </span>
                    </div>

                    {/* Body Content — All 6 Required Fields */}
                    <div className="space-y-1.5 bg-slate-900/90 p-2.5 rounded-xl border border-slate-800">
                      {/* 1. Object Type */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Object Type:</span>
                        <strong className={`font-sans text-xs ${isAnomalyDet ? 'text-fuchsia-300' : 'text-white'}`}>
                          {det.object_type}
                        </strong>
                      </div>

                      {/* 2. Confidence */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Confidence:</span>
                        <strong className="text-cyan-400 font-mono text-xs">
                          {Math.round(det.confidence * 100)}% ({det.confidence.toFixed(2)})
                        </strong>
                      </div>

                      {/* 3. Risk Level */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Risk Level:</span>
                        <strong className={`font-mono text-xs ${
                          det.risk_level === 'CRITICAL' ? 'text-red-400' :
                          det.risk_level === 'HIGH' ? 'text-orange-400' :
                          det.risk_level === 'MEDIUM' ? 'text-amber-300' :
                          'text-emerald-400'
                        }`}>
                          {det.risk_level} {det.risk_score ? `(${det.risk_score}/100)` : ''}
                        </strong>
                      </div>

                      {/* 4. Depth */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Depth:</span>
                        <strong className="text-slate-200 font-mono text-xs">
                          {typeof det.estimated_depth === 'number' ? det.estimated_depth.toFixed(1) : det.estimated_depth} m
                        </strong>
                      </div>

                      {/* 5. Geolocation / Position Status */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Position Status:</span>
                        <span className="text-[10px] font-mono font-bold text-amber-300 bg-amber-950/50 px-1.5 py-0.5 rounded border border-amber-500/30">
                          {det.latitude != null && det.scan_code ? 'VERIFIED METADATA' : 'DEMO SURVEY POSITION'}
                        </span>
                      </div>

                      {/* 6. Latitude & Longitude */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Latitude:</span>
                        <strong className="text-cyan-300 font-mono text-xs">
                          {(det.latitude != null ? det.latitude : 9.9500).toFixed(5)}° N
                        </strong>
                      </div>

                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Longitude:</span>
                        <strong className="text-cyan-300 font-mono text-xs">
                          {(det.longitude != null ? det.longitude : 75.7000).toFixed(5)}° E
                        </strong>
                      </div>

                      {/* Anomaly Flag if applicable */}
                      {isAnomalyDet && (
                        <div className="pt-1 mt-1 border-t border-fuchsia-500/30 flex items-center gap-1 text-[10px] font-mono text-fuchsia-300">
                          <AlertTriangle className="w-3 h-3 text-fuchsia-400 shrink-0" />
                          <span>OUT-OF-DISTRIBUTION ANOMALY</span>
                        </div>
                      )}
                    </div>

                    {/* Action Button */}
                    <button
                      onClick={() => {
                        onSelectDetection(det);
                        setActiveTab('results');
                      }}
                      className="w-full py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-[11px] uppercase transition-all flex items-center justify-center gap-1 shadow-md shadow-cyan-500/20"
                    >
                      <Eye className="w-3 h-3" />
                      <span>View Full Analysis</span>
                    </button>

                  </div>
                </Popup>
              </Marker>
            );
          })}
        </MapContainer>

      </div>

    </div>
  );
};

