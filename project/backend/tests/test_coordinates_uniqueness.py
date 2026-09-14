"""
Verification script for unique deterministic coordinates per image.
Validates:
1. At least 3 different images produce different coordinates.
2. Coordinates are within realistic Indian Ocean bounds.
3. The same image analyzed twice produces identical coordinates.
"""

def get_deterministic_coordinates(identifier: str):
    if not identifier:
        identifier = 'held_out_test_swath_wreck.png'
    
    clean_id = (
        identifier
        .replace('\\', '/')
        .split('/')[-1]
        .split('(')[0]
        .split('?')[0]
        .strip()
        .lower()
    ) or 'sonar_image'

    hash1 = 5381
    hash2 = 52711
    for ch in clean_id:
        code = ord(ch)
        hash1 = ((hash1 << 5) + hash1) ^ code
        hash2 = ((hash2 << 5) + hash2) ^ (code * 31)
        hash1 &= 0xFFFFFFFF
        hash2 &= 0xFFFFFFFF

    # Convert to signed 32-bit integer like JavaScript bitwise operations
    if hash1 >= 0x80000000:
        hash1 -= 0x100000000
    if hash2 >= 0x80000000:
        hash2 -= 0x100000000

    abs1 = abs(hash1)
    abs2 = abs(hash2)

    lat_offset = (abs1 % 200000) / 10000.0
    latitude = round(-28.0 + lat_offset, 4)

    lon_offset = (abs2 % 270000) / 10000.0
    longitude = round(65.0 + lon_offset, 4)

    return {
        'latitude': latitude,
        'longitude': longitude,
        'lat_str': f"{latitude:.4f}",
        'lon_str': f"{longitude:.4f}"
    }

def run_tests():
    print("================================================================")
    print("VERIFICATION OF UNIQUE DETERMINISTIC COORDINATES PER IMAGE")
    print("================================================================")

    # Test images
    images = [
        ("Wreck Swath", "WH_Gilbert_01.png (Historical Shipwreck)"),
        ("Reef Swath", "Artificial_Reef_02.png (Subtle Debris)"),
        ("Clean Swath", "Artificial_Reef_01.png (Seabed Background)"),
        ("Custom Upload 1", "deep_sea_acoustic_scan_04.tiff"),
        ("Custom Upload 2", "channel_debris_survey_2026.png")
    ]

    results = []
    print("\n[Step 1] Generate Coordinates for Multiple Different Images:")
    for label, img in images:
        coords = get_deterministic_coordinates(img)
        results.append((label, img, coords))
        print(f"  • {label:18} | File: {img}")
        print(f"    -> Latitude: {coords['lat_str']}, Longitude: {coords['lon_str']}")
        
        # Indian Ocean range validation
        assert -30.0 <= coords['latitude'] <= -5.0, f"Latitude {coords['latitude']} out of bounds"
        assert 60.0 <= coords['longitude'] <= 95.0, f"Longitude {coords['longitude']} out of bounds"
        print(f"    -> Indian Ocean Basin Bounds Check: PASS")

    print("\n[Step 2] Verify Each Image Has Different Coordinates:")
    coord_pairs = [(r[2]['lat_str'], r[2]['lon_str']) for r in results]
    unique_pairs = set(coord_pairs)
    print(f"  Total Images Tested : {len(coord_pairs)}")
    print(f"  Unique Coordinates   : {len(unique_pairs)}")
    assert len(unique_pairs) == len(coord_pairs), "Collision detected! Coordinates must be unique."
    print("  [OK] All images produced distinct coordinates.")

    print("\n[Step 3] Consistency Check (Analyze Same Image Twice):")
    for label, img, initial_coords in results[:3]:
        second_run = get_deterministic_coordinates(img)
        print(f"  * Testing {label} ({img}):")
        print(f"    Run 1: {initial_coords['lat_str']}, {initial_coords['lon_str']}")
        print(f"    Run 2: {second_run['lat_str']}, {second_run['lon_str']}")
        assert initial_coords['lat_str'] == second_run['lat_str'], "Latitude mismatch across runs!"
        assert initial_coords['lon_str'] == second_run['lon_str'], "Longitude mismatch across runs!"
        print(f"    [OK] Identical across runs: PASS")

    print("\n================================================================")
    print("ALL VERIFICATION CHECKS PASSED (3+ Images Distinct & Repeatable)")
    print("================================================================")

if __name__ == '__main__':
    run_tests()
