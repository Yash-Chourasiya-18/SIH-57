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
    map.setView([lat, lng], 13);
  }, [lat, lng, map]);
  return null;
}

interface AnomalyMapPageProps {
  currentDetection?: Detection | null;
  allDetections?: Detection[];
  onSelectDetection: (det: Detection) => void;
  setActiveTab: (tab: string) => void;
}

export const AnomalyMapPage: React.FC<AnomalyMapPageProps> = ({
  currentDetection,
  allDetections,
  onSelectDetection,
  setActiveTab
}) => {
  const [detections, setDetections] = useState<Detection[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [selectedFilter, setSelectedFilter] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>('');
  
  // Center map on currentDetection from backend if available, avoiding hardcoded fallback
  const [focusedLocation, setFocusedLocation] = useState<{ lat: number; lng: number }>(() => {
    if (currentDetection && typeof currentDetection.latitude === 'number' && typeof currentDetection.longitude === 'number') {
      return { lat: currentDetection.latitude, lng: currentDetection.longitude };
    }
    return { lat: 11.0168, lng: 76.9558 };
  });

  // Automatically pan/recenter map when currentDetection changes
  useEffect(() => {
    if (currentDetection && typeof currentDetection.latitude === 'number' && typeof currentDetection.longitude === 'number') {
      setFocusedLocation({ lat: currentDetection.latitude, lng: currentDetection.longitude });
    }
  }, [currentDetection]);

  // Load detections and merge with newly analyzed detection results
  useEffect(() => {
    async function loadData() {
      setLoading(true);
      try {
        const data = await api.getDetections();
        const combined = [...data];
        const extraItems = [
          ...(allDetections || []),
          ...(currentDetection ? [currentDetection] : [])
        ];
        for (const item of extraItems) {
          if (item && item.detection_code) {
            const exists = combined.some(d => d.detection_code === item.detection_code || (item.id && d.id === item.id));
            if (!exists) {
              combined.unshift(item);
            }
          }
        }
        setDetections(combined);
      } catch (err) {
        console.error('Failed to load map detections', err);
        if (allDetections && allDetections.length > 0) {
          setDetections(allDetections);
        } else if (currentDetection) {
          setDetections([currentDetection]);
        }
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, [currentDetection, allDetections]);

  // Filtered markers with strict coordinate validation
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

  // Simulated Towfish Trackline Path
  const surveyTrackline: [number, number][] = [
    [11.0050, 76.9400],
    [11.0120, 76.9480],
    [11.0168, 76.9558],
    [11.0231, 76.9612],
    [11.0282, 76.9671],
    [11.0350, 76.9750]
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      
      {/* Header & Controls Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-cyan-500/20">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-0.5 rounded text-[10px] font-mono font-bold bg-cyan-950 text-cyan-300 border border-cyan-500/30">
              GEOSPATIAL HYDROGRAPHIC GIS
            </span>
            <span className="text-slate-400 text-xs font-mono">
              NAVAREA VIII • CONTINENTAL SHELF
            </span>
            {currentDetection && (
              <span className="text-cyan-400 text-xs font-mono flex items-center gap-1 bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-500/30">
                <Crosshair className="w-3 h-3 text-cyan-300" />
                TARGET: {currentDetection.detection_code} ({currentDetection.latitude.toFixed(4)}° N, {currentDetection.longitude.toFixed(4)}° E)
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
          zoom={13}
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
            center={[11.0168, 76.9558]}
            radius={900}
            pathOptions={{ color: '#f97316', fillColor: '#f97316', fillOpacity: 0.08, weight: 1.5 }}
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

                      {/* 5. Latitude */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Latitude:</span>
                        <strong className="text-cyan-300 font-mono text-xs">
                          {det.latitude.toFixed(5)}° N
                        </strong>
                      </div>

                      {/* 6. Longitude */}
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-slate-400 uppercase">Longitude:</span>
                        <strong className="text-cyan-300 font-mono text-xs">
                          {det.longitude.toFixed(5)}° E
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

