import json
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from pipeline import load_models, run_pipeline


BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "data" / "sample_videos"
OUTPUT_DIR = BASE_DIR / "outputs"

app = Flask(__name__)

_models = None
_models_lock = threading.Lock()
_run_lock = threading.Lock()


def available_videos():
    if not VIDEO_DIR.exists():
        return []
    return sorted(
        [
            {
                "name": path.name,
                "path": str(path),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            }
            for path in VIDEO_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ],
        key=lambda item: item["name"].lower(),
    )


def get_models():
    global _models
    with _models_lock:
        if _models is None:
            _models = load_models()
    return _models


def output_asset_url(path_str):
    if not path_str:
        return None
    path = Path(path_str)
    return f"/outputs/{path.name}"


def bbox_asset_url(clip_id):
    bbox_path = OUTPUT_DIR / f"clip_{clip_id}_bbox.png"
    if bbox_path.exists():
        return f"/outputs/{bbox_path.name}"
    return None


def persist_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump([result.to_dict() for result in results], handle, indent=2)


def enrich_result(result):
    data = result.to_dict()
    data["frame_url"] = output_asset_url(data.get("frame_path"))
    data["gradcam_url"] = output_asset_url(data.get("gradcam_path"))
    data["bbox_url"] = bbox_asset_url(data["clip_id"])
    return data


@app.get("/")
def index():
    return render_template("index.html", videos=available_videos())


@app.get("/api/videos")
def api_videos():
    return jsonify({"videos": available_videos()})


@app.post("/api/search")
def api_search():
    payload = request.get_json(silent=True) or {}
    video_name = str(payload.get("video", "")).strip()
    query = str(payload.get("query", "")).strip()
    top_k = int(payload.get("top_k", 3) or 3)
    fps = float(payload.get("fps", 2.0) or 2.0)

    if not video_name:
        return jsonify({"error": "Please select a video."}), 400
    if not query:
        return jsonify({"error": "Please enter a query."}), 400

    video_path = VIDEO_DIR / video_name
    if not video_path.exists():
        return jsonify({"error": "Selected video was not found."}), 404

    visual_enc, text_enc, obj_scorer, segmentor = get_models()

    with _run_lock:
        results, metrics = run_pipeline(
            video_path=str(video_path),
            query=query,
            top_k=max(1, min(top_k, 5)),
            fps=max(0.5, min(fps, 4.0)),
            output_dir=str(OUTPUT_DIR),
            visual_enc=visual_enc,
            text_enc=text_enc,
            obj_scorer=obj_scorer,
            segmentor=segmentor,
            return_metrics=True,
        )
        persist_results(results)

    return jsonify(
        {
            "video": video_name,
            "query": query,
            "count": len(results),
            "metrics": metrics,
            "results": [enrich_result(result) for result in results],
        }
    )


@app.get("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
