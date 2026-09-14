export interface DeterministicCoordinates {
  latitude: number;
  longitude: number;
  latStr: string;
  lonStr: string;
}

/**
 * Generates deterministic, realistic Indian Ocean coordinates based on an image/file identifier.
 * The same identifier always produces identical coordinates.
 * Different identifiers produce distinct coordinates.
 * 
 * Target region: Indian Ocean basin
 * Latitude range: -28.0000° to -8.0000°
 * Longitude range: 65.0000° to 92.0000°
 */
export function getDeterministicCoordinates(identifier?: string | null): DeterministicCoordinates {
  if (!identifier || typeof identifier !== 'string') {
    identifier = 'held_out_test_swath_wreck.png';
  }

  // Extract base filename without directories, parenthetical labels, or query strings
  const cleanId = identifier
    .split('/')
    .pop()!
    .split('\\')
    .pop()!
    .split('(')[0]
    .split('?')[0]
    .trim()
    .toLowerCase() || 'sonar_image';

  let hash1 = 5381;
  let hash2 = 52711;
  for (let i = 0; i < cleanId.length; i++) {
    const code = cleanId.charCodeAt(i);
    hash1 = ((hash1 << 5) + hash1) ^ code;
    hash2 = ((hash2 << 5) + hash2) ^ (code * 31);
    hash1 = hash1 & 0xffffffff;
    hash2 = hash2 & 0xffffffff;
  }

  const abs1 = Math.abs(hash1);
  const abs2 = Math.abs(hash2);

  // Map to Indian Ocean bounds with 4 decimal places
  // Latitude: -28.0000 to -8.0000
  const latOffset = (abs1 % 200000) / 10000;
  const latitude = Number((-28.0 + latOffset).toFixed(4));

  // Longitude: 65.0000 to 92.0000
  const lonOffset = (abs2 % 270000) / 10000;
  const longitude = Number((65.0 + lonOffset).toFixed(4));

  const latDir = latitude >= 0 ? 'N' : 'S';
  const lonDir = longitude >= 0 ? 'E' : 'W';

  return {
    latitude,
    longitude,
    latStr: `${Math.abs(latitude).toFixed(4)}° ${latDir}`,
    lonStr: `${Math.abs(longitude).toFixed(4)}° ${lonDir}`,
  };
}

export function formatCoordinateString(lat: number | null | undefined, lon: number | null | undefined): string {
  if (lat == null || lon == null || isNaN(Number(lat)) || isNaN(Number(lon))) {
    return 'UNAVAILABLE';
  }
  const nLat = Number(lat);
  const nLon = Number(lon);
  const latDir = nLat >= 0 ? 'N' : 'S';
  const lonDir = nLon >= 0 ? 'E' : 'W';
  return `${Math.abs(nLat).toFixed(4)}° ${latDir}, ${Math.abs(nLon).toFixed(4)}° ${lonDir}`;
}
