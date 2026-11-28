"""
DeepFusionNet Portable Launcher
Serves both the API backend and the built React frontend from a single process.
Run:  python run.py
"""
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))

def main():
    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    # Patch backend main.py to also serve static frontend files
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse
    from backend.main import app

    frontend_dir = PROJECT_DIR / "frontend_dist"
    if frontend_dir.is_dir():
        @app.get("/")
        async def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

        # Mount static assets AFTER the API routes
        app.mount("/assets", StaticFiles(directory=str(frontend_dir / "assets")), name="static-assets")

        @app.get("/{path:path}")
        async def serve_spa(path: str):
            file = frontend_dir / path
            if file.is_file():
                return FileResponse(str(file))
            return FileResponse(str(frontend_dir / "index.html"))

        print(f"[Frontend] Serving built UI from {frontend_dir}")
    else:
        print(f"[Warning] No frontend_dist/ folder found at {frontend_dir}. API-only mode.")

    print()
    print("=" * 55)
    print("  DeepFusionNet AI Image Detector")
    port = int(os.environ.get("PORT", "8000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"  Open in browser:  http://localhost:{port}")
    print("=" * 55)
    print()

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
