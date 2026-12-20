# -*- coding: utf-8 -*-
import io
import os
import re
import json
import uuid
import time
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

BASE = Path(__file__).resolve().parent.parent
WEB = BASE / "web" / "book_studio.html"
OUTPUT = BASE / "output" / "book_studio"
TTS = os.environ.get("PARSIGO_TTS_URL", "http://127.0.0.1:8000").rstrip("/")
LIMIT = 800

app = FastAPI(title="Persian Audiobook Studio")


class RoleConfig(BaseModel):
    voice: str
    pace: float = Field(default=1.0, ge=0.6, le=1.5)


class Segment(BaseModel):
    role: str = "\u0631\u0627\u0648\u06cc"
    text: str
    read_text: str | None = None
    pause_after: float = Field(default=0.45, ge=0.0, le=5.0)

class Chapter(BaseModel):
    title: str
    segments: list[Segment]


class BookRequest(BaseModel):
    title: str = "کتاب صوتی"
    chapters: list[Chapter]
    roles: dict[str, RoleConfig]
    mode: str = "split"


class PreviewRequest(BaseModel):
    text: str
    read_text: str | None = None
    voice: str
    pace: float = Field(default=1.0, ge=0.6, le=1.5)
    mode: str = "split"

def api(path, method="GET", payload=None):
    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        TTS + path, data=data, headers=headers, method=method
    )

    started = time.perf_counter()
    print(f"[STUDIO API] START {method} {path}", flush=True)

    try:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        with opener.open(request, timeout=600) as response:
            result = response.read()
            elapsed = time.perf_counter() - started
            print(
                f"[STUDIO API] OK {method} {path} "
                f"time={elapsed:.2f}s bytes={len(result)}",
                flush=True
            )
            return result

    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        detail = exc.read().decode("utf-8", errors="replace")
        print(
            f"[STUDIO API] HTTP ERROR {method} {path} "
            f"time={elapsed:.2f}s status={exc.code} detail={detail}",
            flush=True
        )
        raise HTTPException(502, detail)

    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(
            f"[STUDIO API] CONNECTION ERROR {method} {path} "
            f"time={elapsed:.2f}s error={repr(exc)}",
            flush=True
        )
        raise HTTPException(
            503, f"TTS connection error at {path}: {exc}"
        )


def split_text(text):
    text = text.strip()
    if not text:
        return []

    chunks = []
    current = ""

    sentences = re.split(r"(?<=[.!?؟؛۔])\s+", text)

    for sentence in sentences:
        sentence = sentence.strip()

        while len(sentence) > LIMIT:
            cut = sentence.rfind(" ", 0, LIMIT + 1)
            if cut < 1:
                cut = LIMIT

            piece = sentence[:cut].strip()
            sentence = sentence[cut:].strip()

            if current:
                chunks.append(current)
                current = ""

            if piece:
                chunks.append(piece)

        if not sentence:
            continue

        candidate = sentence if not current else current + " " + sentence

        if len(candidate) <= LIMIT:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def synthesize(text, voice, pace, mode):
    result = []
    parts = split_text(text)

    print(
        f"[STUDIO SEGMENT] START voice={voice} "
        f"chars={len(text)} parts={len(parts)}",
        flush=True
    )

    for index, part in enumerate(parts, 1):
        print(
            f"[STUDIO PART] {index}/{len(parts)} "
            f"START chars={len(part)} voice={voice}",
            flush=True
        )

        response = json.loads(api(
            "/api/tts",
            "POST",
            {
                "text": part,
                "voice": voice,
                "pace": pace,
                "mode": mode,
                "engine": "pocket"
            }
        ).decode("utf-8"))

        audio_id = response["id"]
        print(
            f"[STUDIO PART] {index}/{len(parts)} "
            f"TTS DONE id={audio_id} duration={response.get('duration')}",
            flush=True
        )

        # دریافت فوری، چون audio store موتور اصلی حافظه‌ای است.
        audio = api("/api/audio/" + audio_id)
        result.append(audio)

        print(
            f"[STUDIO PART] {index}/{len(parts)} "
            f"AUDIO SAVED bytes={len(audio)}",
            flush=True
        )

    print(
        f"[STUDIO SEGMENT] COMPLETE parts={len(result)}",
        flush=True
    )
    return result


def safe_name(value):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    return value.strip(" .")[:70] or "audiobook"


def combine_wavs(blobs, target, pause):
    arrays = []
    rate = None

    for index, blob in enumerate(blobs):
        audio, sr = sf.read(
            io.BytesIO(blob),
            dtype="float32",
            always_2d=False
        )

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if rate is None:
            rate = sr
        elif rate != sr:
            raise ValueError("Audio sample-rate mismatch")

        if len(audio):
            arrays.append(audio)

        if index < len(blobs) - 1 and pause > 0:
            arrays.append(np.zeros(int(rate * pause), dtype=np.float32))

    if not arrays:
        raise ValueError("No audio generated")

    merged = np.concatenate(arrays)

    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), merged, rate, subtype="PCM_16")

    return {
        "duration": round(len(merged) / rate, 2),
        "sample_rate": rate
    }


def combine_wavs_variable(blobs, pauses, target):
    if not blobs:
        raise ValueError("No audio generated")

    arrays = []
    rate = None

    for index, blob in enumerate(blobs):
        audio, sr = sf.read(
            io.BytesIO(blob),
            dtype="float32",
            always_2d=False
        )

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if rate is None:
            rate = sr
        elif rate != sr:
            raise ValueError("Audio sample-rate mismatch")

        if len(audio):
            arrays.append(audio)

        if index < len(blobs) - 1:
            pause = float(pauses[index]) if index < len(pauses) else 0.0
            pause = max(0.0, min(5.0, pause))
            if pause > 0:
                arrays.append(
                    np.zeros(int(rate * pause), dtype=np.float32)
                )

    if not arrays:
        raise ValueError("No audio generated")

    merged = np.concatenate(arrays)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), merged, rate, subtype="PCM_16")

    return {
        "duration": round(len(merged) / rate, 2),
        "sample_rate": rate
    }



@app.get("/")
def index():
    if not WEB.is_file():
        raise HTTPException(500, "Studio HTML missing")
    return FileResponse(WEB)


@app.get("/api/studio/health")
def health():
    config = json.loads(api("/api/config").decode("utf-8"))
    return {
        "ok": True,
        "tts_url": TTS,
        "engines": config.get("engines", [])
    }


@app.get("/api/studio/voices")
def voices():
    return json.loads(api("/api/voices").decode("utf-8"))


@app.post("/api/studio/preview")
def preview(req: PreviewRequest):
    if not req.text.strip():
        raise HTTPException(400, "متن خالی است.")

    if len(req.text) > 4000:
        raise HTTPException(400, "متن پیش‌نمایش بیش از حد طولانی است.")

    preview_text = (req.read_text or "").strip() or req.text.strip()
    blobs = synthesize(
        preview_text, req.voice, req.pace, req.mode
    )

    target = OUTPUT / "_preview.wav"
    combine_wavs(blobs, target, 0.25)

    return FileResponse(
        target,
        media_type="audio/wav",
        filename="preview.wav"
    )



@app.post("/api/studio/create")
def create_book(req: BookRequest):
    if not req.chapters:
        raise HTTPException(400, "????? ?? ??? ???? ???.")

    if not req.roles:
        raise HTTPException(400, "?????? ???? ????? ??? ?????.")

    book_id = uuid.uuid4().hex[:10]
    folder = OUTPUT / book_id
    folder.mkdir(parents=True, exist_ok=True)

    chapter_results = []
    all_chapters = []

    try:
        for ci, chapter in enumerate(req.chapters, 1):
            segment_audio = []
            segment_pauses = []

            chapter_dir = folder / f"chapter_{ci:02d}"
            chapter_dir.mkdir(parents=True, exist_ok=True)

            segment_manifest = []

            for si, segment in enumerate(chapter.segments, 1):
                original_text = segment.text.strip()

                if not original_text:
                    continue

                reading_text = (
                    (segment.read_text or "").strip()
                    or original_text
                )

                role = segment.role.strip() or "\u0631\u0627\u0648\u06cc"
                settings = req.roles.get(role)

                if settings is None:
                    raise HTTPException(
                        400,
                        f"????? ???? ??? {role} ?????? ???? ???."
                    )

                blobs = synthesize(
                    reading_text,
                    settings.voice,
                    settings.pace,
                    req.mode
                )

                if not blobs:
                    raise ValueError(
                        f"No audio generated for segment {si}"
                    )

                # Preserve every internal TTS part.
                for pi, blob in enumerate(blobs, 1):
                    part_file = chapter_dir / (
                        f"segment_{si:03d}_part_{pi:02d}.wav"
                    )
                    part_file.write_bytes(blob)

                # Join internal parts of this dialogue.
                # This pause is independent of the next dialogue's pause.
                segment_file = chapter_dir / (
                    f"segment_{si:03d}.wav"
                )

                segment_stats = combine_wavs(
                    blobs,
                    segment_file,
                    0.25
                )

                segment_audio.append(segment_file.read_bytes())
                segment_pauses.append(segment.pause_after)

                segment_manifest.append({
                    "index": si,
                    "role": role,
                    "text": original_text,
                    "read_text": segment.read_text,
                    "voice": settings.voice,
                    "pace": settings.pace,
                    "pause_after": segment.pause_after,
                    "parts": len(blobs),
                    "file": segment_file.name,
                    **segment_stats
                })

            if not segment_audio:
                continue

            chapter_file = folder / f"chapter_{ci:02d}.wav"

            # Variable pause is applied only between dialogues.
            stats = combine_wavs_variable(
                segment_audio,
                segment_pauses,
                chapter_file
            )

            chapter_results.append({
                "title": chapter.title,
                "file": chapter_file.name,
                "url": f"/api/studio/download/{book_id}/{chapter_file.name}",
                **stats
            })

            all_chapters.append(chapter_file.read_bytes())

            (chapter_dir / "manifest.json").write_text(
                json.dumps(
                    segment_manifest,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

        if not all_chapters:
            raise HTTPException(400, "??? ????? ????? ???.")

        full_name = safe_name(req.title) + "_full.wav"
        full_file = folder / full_name

        full_stats = combine_wavs(
            all_chapters,
            full_file,
            1.8
        )

        result = {
            "id": book_id,
            "title": req.title,
            "chapters": chapter_results,
            "full_book": {
                "file": full_file.name,
                "url": f"/api/studio/download/{book_id}/{full_file.name}",
                **full_stats
            }
        }

        (folder / "book.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        return result

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/api/studio/download/{book_id}/{filename}")
def download(book_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{10}", book_id):
        raise HTTPException(400, "Invalid book ID")

    if Path(filename).name != filename:
        raise HTTPException(400, "Invalid filename")

    target = OUTPUT / book_id / filename

    if not target.is_file():
        raise HTTPException(404, "File not found")

    return FileResponse(
        target,
        media_type="audio/wav",
        filename=filename
    )


if __name__ == "__main__":
    print("Audiobook Studio: http://127.0.0.1:8001")
    print("Parsigo TTS:", TTS)
    uvicorn.run(app, host="127.0.0.1", port=8001)
