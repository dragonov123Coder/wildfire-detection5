"""Mock phone client for testing the rgb_only (phone/IP-cam) pipeline without
a real device. Registers itself as a phone unit, then POSTs sample JPEG
frames to /api/units/<unit_id>/frame at a fixed interval -- exercises the
exact HTTP path capture.js uses, just from the command line.

Usage:
    python scripts/mock_phone_client.py --host localhost --port 8080
    python scripts/mock_phone_client.py --image packet/rgb.jpg --interval 1
"""
import argparse
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = ROOT / 'packet' / 'rgb.jpg'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--image', default=str(DEFAULT_IMAGE), help='JPEG file to send as every frame')
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--lat', type=float, default=55.0)
    parser.add_argument('--lon', type=float, default=-115.0)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)
    jpeg_bytes = image_path.read_bytes()

    base_url = f"http://{args.host}:{args.port}"

    resp = requests.post(f"{base_url}/api/units/register_phone", json={'lat': args.lat, 'lon': args.lon})
    resp.raise_for_status()
    unit = resp.json()
    unit_id = unit['unit_id']
    print(f"Registered as {unit_id} ({unit['name']})")
    print(f"Dashboard: {base_url}/units/{unit_id}")

    print(f"Sending frames every {args.interval}s (Ctrl+C to stop)")
    try:
        while True:
            files = {'frame': ('frame.jpg', jpeg_bytes, 'image/jpeg')}
            data = {'lat': args.lat, 'lon': args.lon}
            try:
                r = requests.post(f"{base_url}/api/units/{unit_id}/frame", files=files, data=data, timeout=10)
                if not r.ok:
                    print(f"Upload failed: {r.status_code} {r.text}")
            except requests.RequestException as e:
                print(f"Upload error: {e}")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopping")


if __name__ == '__main__':
    main()
