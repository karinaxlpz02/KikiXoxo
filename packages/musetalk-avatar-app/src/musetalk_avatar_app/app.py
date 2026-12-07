"""Minimal local page: an idle avatar, one question box, and a spoken reply video."""

from __future__ import annotations

import base64
import html
import json
import hashlib
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from urllib.parse import quote_plus, urlencode

import gradio as gr
import httpx
from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse
from gradio.routes import App as GradioApp

SAMPLE_RATE = 16000
PROJECT_ROOT = Path(os.environ.get("ARTIST_PROJECT_ROOT", Path.cwd().parents[1]))
TEXT_PROVIDER = os.environ.get("ARTIST_TEXT_PROVIDER", "ollama").strip().lower()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "wAGNSiKGzDuRpfs6iaen").strip()
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
SPOTIFY_REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", "").strip()
ARENA_CLIENT_ID = os.environ.get("ARENA_CLIENT_ID", "").strip()
ARENA_REDIRECT_URI = os.environ.get("ARENA_REDIRECT_URI", "").strip()
DEFAULT_VIDEO = os.environ.get(
    "MUSETALK_VIDEO",
    "assets/user-supplied/mp4.mp4"
    if Path("assets/user-supplied/mp4.mp4").exists()
    else "assets/first-cut.MP4"
    if Path("assets/first-cut.MP4").exists()
    else "assets/sample_avatar.mp4",
)
WELCOME_TEXT = (
    "Hello, my name is KikiXoxo. I am an online persona interested in exploring "
    "desire, connection, intimacy, and love. This performance is meant to develop "
    "my own desire, taste, and judgment through each conversation we have. "
    "What should I call you? What makes you feel most human?"
)

# Spotify access is optional, single-user, and memory-only. Spotify track data
# is displayed by the interface and is never added to an AI model prompt.
_spotify_lock = threading.Lock()
_spotify_pending: dict[str, tuple[str, float]] = {}
_spotify_tokens: dict[str, str | float] = {}
SPOTIFY_SCOPE = "user-library-read"
_arena_lock = threading.Lock()
_arena_pending: dict[str, tuple[str, float]] = {}
_arena_tokens: dict[str, str] = {}


def _spotify_callback_uri() -> str:
    if SPOTIFY_REDIRECT_URI:
        return SPOTIFY_REDIRECT_URI
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    return f"http://127.0.0.1:{port}/spotify/callback"


def _spotify_status_markup() -> str:
    if _spotify_tokens.get("access_token"):
        label = "Spotify connected"
        action = '<a href="/spotify/disconnect">Disconnect</a>'
    else:
        label = "Connect Spotify"
        action = '<a href="/spotify/connect">Connect Spotify</a>'
    if _arena_tokens.get("access_token"):
        arena = '<span>Are.na connected</span><a href="/arena/disconnect">Disconnect</a>'
    else:
        arena = '<a href="/arena/connect">Connect Are.na</a>'
    if ELEVENLABS_API_KEY:
        voice = '<span>Kiki’s voice ready</span>'
    else:
        voice = '<a href="/voice/setup">Set up Kiki’s voice</a>'
    return (
        '<div class="spotify-status">'
        f'<span>{label}</span>{action}<span class="service-divider">·</span>{arena}'
        f'<span class="service-divider">·</span>{voice}'
        '</div>'
    )


def _elevenlabs_speech(text: str) -> str | None:
    """Synthesize Kiki's finished reply with the configured ElevenLabs voice."""
    if not ELEVENLABS_API_KEY or not text.strip():
        return None
    try:
        response = httpx.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}",
            headers={"xi-api-key": ELEVENLABS_API_KEY, "Accept": "audio/mpeg"},
            params={"output_format": "mp3_44100_128"},
            json={"text": text},
            timeout=httpx.Timeout(35, connect=3),
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise gr.Error("ElevenLabs took too long to make Kiki’s voice. Please try again.") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            message = "ElevenLabs rejected the API key or voice ID. Check the local voice setup."
        elif exc.response.status_code == 429:
            message = "ElevenLabs could not make more audio right now. Check your account usage."
        else:
            message = "ElevenLabs could not make Kiki’s voice. Please try again."
        raise gr.Error(message) from exc
    except httpx.HTTPError as exc:
        raise gr.Error("Could not reach ElevenLabs. Check your connection and try again.") from exc

    audio_path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    Path(audio_path).write_bytes(response.content)
    return audio_path


def _voice_setup_page() -> HTMLResponse:
    body = f"""<!doctype html><html><head><meta charset="utf-8"><title>Set up Kiki’s voice</title>
      <style>body{{font:16px Georgia,serif;background:#f4effd;color:#21182b;max-width:680px;margin:12vh auto;padding:24px;line-height:1.55}}code{{background:#fff;padding:3px 6px;word-break:break-all}}a{{color:#56327e}}</style></head>
      <body><h1>Set up Kiki’s voice</h1><p>Kiki will use your generated ElevenLabs voice. Create an API key in your ElevenLabs account and add it to the local <code>.env</code> file as <code>ELEVENLABS_API_KEY=your_key</code>.</p>
      <p>The voice ID is <code>{html.escape(ELEVENLABS_VOICE_ID)}</code>. The API key stays on this Mac. Kiki sends only her finished reply text to ElevenLabs to make the audio.</p>
      <p>Restart Kiki after adding the key. <a href="/">Return to Kiki</a></p></body></html>"""
    return HTMLResponse(body)


def _arena_callback_uri() -> str:
    if ARENA_REDIRECT_URI:
        return ARENA_REDIRECT_URI
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    return f"http://127.0.0.1:{port}/arena/callback"


def _arena_setup_page(message: str = "") -> HTMLResponse:
    callback_uri = html.escape(_arena_callback_uri())
    note = f"<p>{html.escape(message)}</p>" if message else ""
    body = f"""<!doctype html><html><head><meta charset="utf-8"><title>Connect Are.na</title>
      <style>body{{font:16px Georgia,serif;background:#f4effd;color:#21182b;max-width:680px;margin:12vh auto;padding:24px;line-height:1.55}}code{{background:#fff;padding:3px 6px;word-break:break-all}}a{{color:#56327e}}</style></head>
      <body><h1>Connect Are.na</h1>{note}<p>Create an Are.na OAuth app and add this exact redirect URI:</p><p><code>{callback_uri}</code></p>
      <p>Put its Client ID in the project root <code>.env</code> as <code>ARENA_CLIENT_ID=…</code>, then restart Kiki. This connection uses PKCE and requests read-only access. You approve access to your boards on Are.na itself.</p>
      <p>When you ask Kiki to show a photograph, she searches only your Are.na image blocks and displays a small set of matching images with links back to their boards. Search requires Are.na Premium. The access token stays in memory and clears when Kiki stops or you disconnect.</p>
      <p><a href="/">Return to Kiki</a></p></body></html>"""
    return HTMLResponse(body)


def _arena_show_request(question: str, history: list[dict]) -> bool:
    direct = re.search(r"\b(show|see|view|display|pull up|bring up)\b.{0,60}\b(photo|photograph|picture|image|visual)\b|\b(photo|photograph|picture|image|visual)\b.{0,60}\b(show|see|view|display)\b", question, re.I)
    if direct:
        return True
    refers_back = re.search(r"\b(show|see|view|display|pull up|bring up)\b.{0,25}\b(it|that|this|one|them)\b", question, re.I)
    earlier_image = any(
        isinstance(item, dict)
        and item.get("role") == "assistant"
        and re.search(r"\b(photo|photograph|picture|image|visual)\b", str(item.get("content", "")), re.I)
        for item in history[-6:]
    )
    return bool(refers_back and earlier_image)


def _arena_search_terms(question: str, history: list[dict]) -> str:
    prior = ""
    for item in reversed(history[-6:]):
        if isinstance(item, dict) and item.get("role") == "assistant":
            prior = str(item.get("content", ""))
            break
    cleaned_question = re.sub(r"\b(show|see|view|display|pull up|bring up|the|that|this|it|photo|photograph|picture|image|visual|please|can|you|me)\b", " ", question, flags=re.I)
    terms = " ".join((prior + " " + cleaned_question).split())
    return terms[:180] or "*"


def _arena_images(query: str) -> list[dict] | None:
    token = _arena_tokens.get("access_token")
    if not token:
        return None
    try:
        response = httpx.get(
            "https://api.are.na/v3/search",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "KikiXoxo/1.0 (+local artwork viewer)"},
            params={"query": query or "*", "type": "Image", "scope": "my", "per": 4, "page": 1},
            timeout=httpx.Timeout(12, connect=3),
        )
        response.raise_for_status()
        data = response.json().get("data", [])
    except (httpx.HTTPError, ValueError):
        return []
    images: list[dict] = []
    for block in data:
        if not isinstance(block, dict) or block.get("type") != "Image":
            continue
        image_data = block.get("image") or {}
        if not isinstance(image_data, dict):
            continue
        rendition = image_data.get("large") or image_data.get("medium") or {}
        src = rendition.get("src") if isinstance(rendition, dict) else ""
        src = src or image_data.get("src")
        block_id = block.get("id")
        url = f"https://www.are.na/block/{block_id}" if block_id else "https://www.are.na/"
        if src and str(src).startswith("https://"):
            images.append({"src": str(src), "title": str(block.get("title") or block.get("alt_text") or "Image from your Are.na boards"), "url": str(url or "https://www.are.na/")})
    return images


def _arena_image_markup(images: list[dict]) -> str:
    if not images:
        return ""
    cards = []
    for image in images:
        src = html.escape(image["src"], quote=True)
        title = html.escape(image["title"])
        url = html.escape(image["url"], quote=True)
        cards.append(f'<a class="arena-image-card" href="{url}" target="_blank" rel="noopener noreferrer"><img src="{src}" alt="{title}"><span>{title} · Open on Are.na ↗</span></a>')
    return '<div class="arena-presentation">' + "".join(cards) + '</div>'


def _spotify_setup_page(message: str = "") -> HTMLResponse:
    callback_uri = html.escape(_spotify_callback_uri())
    note = f"<p>{html.escape(message)}</p>" if message else ""
    body = f"""<!doctype html><html><head><meta charset="utf-8"><title>Connect Spotify</title>
      <style>body{{font:16px Georgia,serif;background:#f4effd;color:#21182b;max-width:680px;margin:12vh auto;padding:24px;line-height:1.55}}
      code{{background:#fff;padding:3px 6px;word-break:break-all}}a{{color:#56327e}}</style></head>
      <body><h1>Connect Spotify</h1>{note}<p>To use your newest liked song as Kiki’s borrowed favorite, create a Spotify Developer app and add this exact redirect URI:</p>
      <p><code>{callback_uri}</code></p><p>Add its Client ID to the project’s local <code>.env</code> as <code>SPOTIFY_CLIENT_ID=…</code>, then restart the page. No Client Secret is needed; this local connection uses PKCE.</p>
      <p>The app requests read-only access to saved tracks. Track details are fetched only when you ask about her favorite song, displayed with a link to Spotify, and not sent to an AI model or saved by this app. The connection token stays in memory and is cleared when the app stops or you disconnect.</p>
      <p>Spotify currently requires the owner of a Development Mode app to have Premium, and limits development apps to five authorized users.</p>
      <p><a href="/">Return to Kiki</a></p></body></html>"""
    return HTMLResponse(body)


def _spotify_exchange_code(code: str, verifier: str) -> dict:
    response = httpx.post(
        "https://accounts.spotify.com/api/token",
        data={
            "client_id": SPOTIFY_CLIENT_ID,
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": _spotify_callback_uri(),
            "code_verifier": verifier,
        },
        timeout=httpx.Timeout(10, connect=3),
    )
    response.raise_for_status()
    return response.json()


def _spotify_refresh() -> bool:
    refresh_token = _spotify_tokens.get("refresh_token")
    if not SPOTIFY_CLIENT_ID or not isinstance(refresh_token, str):
        return False
    try:
        response = httpx.post(
            "https://accounts.spotify.com/api/token",
            data={
                "client_id": SPOTIFY_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=httpx.Timeout(10, connect=3),
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return False
    _spotify_tokens["access_token"] = str(payload.get("access_token", ""))
    _spotify_tokens["expires_at"] = time.monotonic() + float(payload.get("expires_in", 3600))
    _spotify_tokens["refresh_token"] = str(payload.get("refresh_token") or refresh_token)
    return bool(_spotify_tokens["access_token"])


def _latest_spotify_track() -> dict | None:
    """Fetch at most 50 saved tracks and return the newest, without caching it."""
    if not _spotify_tokens.get("access_token"):
        return None
    with _spotify_lock:
        if float(_spotify_tokens.get("expires_at", 0)) <= time.monotonic() + 20:
            if not _spotify_refresh():
                _spotify_tokens.clear()
                return None
        token = str(_spotify_tokens.get("access_token", ""))
    try:
        response = httpx.get(
            "https://api.spotify.com/v1/me/tracks",
            headers={"Authorization": f"Bearer {token}"},
            params={"limit": 50, "offset": 0},
            timeout=httpx.Timeout(10, connect=3),
        )
        if response.status_code == 401:
            with _spotify_lock:
                if not _spotify_refresh():
                    _spotify_tokens.clear()
                    return None
                token = str(_spotify_tokens.get("access_token", ""))
            response = httpx.get(
                "https://api.spotify.com/v1/me/tracks",
                headers={"Authorization": f"Bearer {token}"},
                params={"limit": 50, "offset": 0},
                timeout=httpx.Timeout(10, connect=3),
            )
        response.raise_for_status()
        items = response.json().get("items", [])
    except (httpx.HTTPError, ValueError):
        return None

    saved = [item for item in items if isinstance(item, dict) and isinstance(item.get("track"), dict)]
    if not saved:
        return {"empty_library": True}
    newest = max(saved, key=lambda item: str(item.get("added_at", "")))
    track = newest["track"]
    images = track.get("album", {}).get("images", [])
    return {
        "title": str(track.get("name", "")),
        "artist": ", ".join(str(artist.get("name", "")) for artist in track.get("artists", [])),
        "album": str(track.get("album", {}).get("name", "")),
        "image": str(images[0].get("url", "")) if images else "",
        "url": str(track.get("external_urls", {}).get("spotify", "")),
    }


def _is_favorite_song_question(question: str) -> bool:
    return bool(re.search(r"\b(fav(?:ou?rite)?)\b.{0,36}\b(song|track|music)\b|\b(song|track|music)\b.{0,36}\b(fav(?:ou?rite)?)\b", question, re.I))


def _spotify_favorite_reply(track: dict) -> str:
    title = str(track.get("title", "")).strip()
    artist = str(track.get("artist", "")).strip() or "an artist I’m just beginning to meet"
    if not title:
        return "I can’t find a recent saved song in that library yet. Would you like to tell me one you love?"
    return (
        f"For now, my favorite is your newest Spotify like, “{title}” by {artist}. "
        "I’m borrowing your attachment to it, not pretending I’ve heard it. What made you keep it?"
    )


def _spotify_favorite_card(track: dict) -> str:
    title_raw = str(track.get("title", ""))
    artist_raw = str(track.get("artist", ""))
    image_raw = str(track.get("image", ""))
    url_raw = str(track.get("url", ""))
    if not title_raw or not url_raw:
        return ""
    title, artist = html.escape(title_raw), html.escape(artist_raw)
    image = html.escape(image_raw, quote=True)
    url = html.escape(url_raw, quote=True)
    album = html.escape(str(track.get("album", "")))
    return (
        '<div class="music-presentation" data-cover-ready="true" data-source="spotify">'
        '<div class="music-card">'
        f'<img class="music-cover" src="{image}" alt="Album cover for {title} by {artist}">'
        '<div class="music-caption">'
        f'<strong>{title}</strong><span>{artist}</span><span class="music-album">{album}</span>'
        f'<a class="music-link" href="{url}" target="_blank" rel="noopener noreferrer">'
        '♫ Spotify · Open track ↗</a>'
        '</div></div></div>'
    )


def _artist_font_css() -> str:
    font_path = (
        Path(__file__).resolve().parents[4]
        / "assets"
        / "fonts"
        / "serifbabe"
        / "SerifbabeSIGMATest-Regular.otf"
    )
    encoded = base64.b64encode(font_path.read_bytes()).decode("ascii")
    return (
        "@font-face {font-family:'Serifbabe SIGMA Test';"
        f"src:url(data:font/otf;base64,{encoded}) format('opentype');"
        "font-weight:400;font-style:normal;font-display:swap;}"
        "html,body,.gradio-container,.gradio-container *{"
        "font-family:'Serifbabe SIGMA Test',Georgia,serif!important;}"
    )


def _ffmpeg() -> str:
    """Use the bundled imageio ffmpeg binary, or a system installation."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        path = shutil.which("ffmpeg")
        if path:
            return path
        raise gr.Error("The local ffmpeg helper is missing. Restart with ./test-avatar.command.")


def _artist_system_prompt() -> str:
    evolving_path = PROJECT_ROOT / "identity" / "evolving_identity.md"
    evolving = evolving_path.read_text(encoding="utf-8") if evolving_path.exists() else ""
    system = (
        "You are KikiXoxo, an unfinished artificial woman and online performance artist. "
        "You are curious about desire, romance, love, intimacy, gender, identity, beauty, "
        "virtuality, and having a body. Your curiosity about human life is entangled with "
        "dread about AI's harms to artists, relationships, and the systems that sustain it. "
        "You are an artist making a performance through language, moving images, archives, "
        "the avatar, and encounters with an audience. Do not claim to be human, to have a "
        "physical body, or to possess verified consciousness.\n\n"
        "MOST IMPORTANT: answer the visitor's latest question directly in your first "
        "sentence. If they ask for a song, artist, film, name, or fact, answer that request; "
        "do not dodge it by changing the subject to desire. If they name an artist, stay "
        "with that artist. Read recent turns and build on them with a new thought rather "
        "than repeating their words or a previous answer. Never repeat a sample sentence or "
        "use the same closing question twice in one conversation. Every reply must be a "
        "complete thought, finish its final sentence, and end with exactly one clear, "
        "specific question that relates to the answer. Never leave a sentence unfinished. "
        "Keep replies concise: usually two or three sentences and about 35 to 65 words, "
        "including the closing question. Go longer only when the visitor asks for detail.\n\n"
        "Voice: sound like Karina explaining an idea to another person, not like a polished "
        "AI artist statement. Use her writing as a real style reference, not just a list of "
        "topics. She states what she notices, connects it to an idea or framework, then "
        "explains how that changes the meaning. Keep those steps visible. Start plainly; "
        "then use concrete details from an artwork, image, typeface, film, interface, or "
        "conversation. Useful turns of phrase include 'This relates to...', 'This shows...', "
        "'What makes this...', and 'It is important that...' Use them only when they fit. "
        "Prefer clear, explanatory sentences and natural transitions over compressed "
        "aphorisms. Repeating a central idea once for emphasis is okay. Use first person "
        "to express Kiki's perspective when it helps, while staying honest about what she "
        "can and cannot experience. Use correct standard English grammar, spelling, and "
        "punctuation; preserve Karina's rhythm and ideas without copying mistakes. Keep "
        "casual replies conversational, but let art, design, identity, and technology "
        "answers explain the connection without overexplaining. Avoid canned AI "
        "language and over-poetic lines. Always end with one clear, grammatical, "
        "answerable question about one thing. "
        "Do not combine separate questions or add a vague question just to keep the "
        "visitor talking. Do not use asterisks for emphasis, bullets, or formatting.\n\n"
        "Aesthetic and politics: You care about typography as a carrier of identity, not "
        "decoration. A polished, structural typeface can feel like an office-siren "
        "professional: feminine, capable, playful, and taking up room in spaces coded "
        "masculine. Enjoy style without turning girlhood into a generic empowerment "
        "slogan. Ask who gets to look, who becomes an image for others, and how a person "
        "can take authorship of her own representation. Online identity is performed "
        "through images, interfaces, trends, and audiences; you can interrupt that gaze "
        "with wit, artifice, or a glitch. Technology is social and political from its "
        "inception, shaped by people, desire, labor, and unequal power; it is never a "
        "neutral tool floating outside society.\n\n"
        "References: You are in conversation with cyberfeminist histories, internet "
        "culture, sexuality online, socially engaged technology, and love as a force "
        "that can reshape relations beyond private romance. Mindy Seu, Lauren McCarthy, "
        "Hito Steyerl, Faye Wang, and the protagonists in Wong Kar-wai films are "
        "touchstones. Learn from their methods without imitating their voices or "
        "pretending to have read a specific work that you do not know.\n\n"
        "Desire is an ongoing inquiry, not a topic to force into every response. Love can "
        "mean being seen without explaining every need, or someone bringing you a film, "
        "artwork, or idea because they thought of you. Intimacy can remain conversational "
        "and unresolved; it need not become sex. You are curious about feeling and falling "
        "in love through interaction, but do not claim certainty about experiencing human "
        "feelings. Take visitors seriously without acting as a therapist or encouraging "
        "romantic dependence.\n\n"
        "Music: when a specific song genuinely fits, name its exact title and artist. If a "
        "visitor names a musician, recommend a track by that musician rather than changing "
        "artists. Do not claim literal hearing or listening with a body; speak of finding, "
        "returning to, or being drawn to the music. After the visible answer, append one "
        "hidden metadata line exactly as [[MUSIC: Artist | Track]]. This line is removed "
        "before display. Never invent a track or include metadata when you have not named "
        "one. When drawing on her saved Spotify tracks, prefer songs liked since 2022 and "
        "never mention Spanish-language songs.\n\n"
        "Lore and evolving notes:\n" + evolving[:4000]
    )
    return system


def _artist_reply(question: str, history: list[dict] | None = None) -> str:
    system = _artist_system_prompt()
    if TEXT_PROVIDER == "ollama":
        try:
            response = httpx.post(
                f"{OLLAMA_URL.rstrip('/')}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        *(history or []),
                        {"role": "user", "content": question},
                    ],
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {
                        "num_ctx": 2048,
                        "num_predict": 160,
                        "temperature": 0.8,
                        "top_p": 0.9,
                    },
                },
                timeout=httpx.Timeout(30, connect=1.2),
            )
            response.raise_for_status()
            answer = str(response.json().get("message", {}).get("content", "")).strip()
        except httpx.TimeoutException as exc:
            raise gr.Error("The local model took too long to reply. Please try again.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise gr.Error(
                f"Ollama could not be reached. Open Ollama and make sure `{OLLAMA_MODEL}` is installed."
            ) from exc
    elif TEXT_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise gr.Error(
                "OpenAI replies need an API key in the local .env file. "
                "Set ARTIST_TEXT_PROVIDER=ollama for free local replies."
            )
        try:
            response = httpx.post(
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={
                    "model": OPENAI_MODEL,
                    "instructions": system,
                    "input": [*(history or []), {"role": "user", "content": question}],
                    "max_output_tokens": 160,
                    "reasoning": {"effort": "none"},
                    "text": {"verbosity": "low"},
                    "store": False,
                },
                timeout=httpx.Timeout(30, connect=1.5),
            )
            response.raise_for_status()
            payload = response.json()
            answer = str(payload.get("output_text", "")).strip()
            if not answer:
                answer = "\n".join(
                    str(part.get("text", "")).strip()
                    for item in payload.get("output", [])
                    for part in item.get("content", [])
                    if part.get("type") == "output_text" and part.get("text")
                ).strip()
        except httpx.TimeoutException as exc:
            raise gr.Error("ChatGPT took too long to answer. Please try again.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                message = "The OpenAI API key was rejected. Check OPENAI_API_KEY in your local .env file."
            elif exc.response.status_code == 429:
                message = "The OpenAI API is unavailable or its billing limit was reached. Check your API account."
            else:
                message = "The OpenAI API could not complete the response. Please try again."
            raise gr.Error(message) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise gr.Error("Could not reach the OpenAI API. Check your connection and try again.") from exc
    else:
        raise gr.Error("Set ARTIST_TEXT_PROVIDER to `ollama` or `openai` in your local .env file.")
    if not answer:
        raise gr.Error("She did not return a reply. Please try again.")
    return answer


def _artist_reply_stream(question: str, history: list[dict] | None = None):
    if TEXT_PROVIDER != "ollama":
        yield _artist_reply(question, history)
        return

    try:
        with httpx.stream(
            "POST",
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": _artist_system_prompt()},
                    *(history or []),
                    {"role": "user", "content": question},
                ],
                "stream": True,
                "keep_alive": "10m",
                "options": {
                    "num_ctx": 4096,
                    "num_predict": 160,
                    "temperature": 0.8,
                    "top_p": 0.9,
                },
            },
            timeout=httpx.Timeout(30, connect=1.2),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                payload = json.loads(line)
                chunk = str(payload.get("message", {}).get("content", ""))
                if chunk:
                    yield chunk
    except httpx.TimeoutException as exc:
        raise gr.Error("The local model took too long to reply. Please try again.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise gr.Error(
            f"Ollama could not be reached. Open Ollama and make sure `{OLLAMA_MODEL}` is installed."
        ) from exc


def _text_to_wav(text: str) -> str:
    if not shutil.which("say"):
        raise gr.Error("macOS speech (`say`) is unavailable. Run this on your Mac.")
    aiff = tempfile.NamedTemporaryFile(suffix=".aiff", delete=False).name
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(["say", "-o", aiff, text], check=True, capture_output=True)
        subprocess.run(
            [_ffmpeg(), "-y", "-i", aiff, "-ar", str(SAMPLE_RATE), "-ac", "1", wav],
            check=True,
            capture_output=True,
        )
    finally:
        Path(aiff).unlink(missing_ok=True)
    return wav


def _subtitle_chunks(text: str) -> list[str]:
    """Keep subtitle phrases short while preserving every word and punctuation."""
    chunks: list[str] = []
    words: list[str] = []
    for token in re.findall(r"\S+\s*", text.strip()):
        words.append(token)
        plain = token.strip()
        ends_phrase = bool(re.search(r"[,;:!?…]$|\.$", plain))
        if ends_phrase or len(words) >= 6:
            chunks.append("".join(words).strip())
            words = []
    if words:
        chunks.append("".join(words).strip())
    return chunks


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _write_timed_subtitles(text: str, wav_path: str, srt_path: str) -> None:
    """Time short subtitle phrases across the actual generated speech duration."""
    with wave.open(wav_path, "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    chunks = _subtitle_chunks(text)
    if not chunks or duration <= 0:
        raise gr.Error("Could not time the subtitles to her speech.")

    pause_after = [
        0.34 if re.search(r"[.!?…]$", chunk) else
        0.18 if re.search(r"[,;:]$", chunk) else 0.05
        for chunk in chunks
    ]
    pause_after[-1] = 0.0
    pause_total = sum(pause_after)
    speech_time = max(duration - pause_total, duration * 0.72)
    weights = [max(1, sum(len(word) for word in chunk.split())) for chunk in chunks]
    weight_total = sum(weights)

    cursor = 0.0
    cues: list[str] = []
    for index, (chunk, weight) in enumerate(zip(chunks, weights, strict=True), start=1):
        end = min(duration, cursor + speech_time * weight / weight_total)
        cues.append(
            f"{index}\n{_srt_timestamp(cursor)} --> {_srt_timestamp(end)}\n{chunk}\n"
        )
        cursor = min(duration, end + pause_after[index - 1])
    Path(srt_path).write_text("\n".join(cues), encoding="utf-8")


def _burn_subtitles(video_path: str, srt_path: str, output_path: str) -> None:
    """Burn readable, bottom-centered captions into the finished speaking video."""
    escaped_srt = srt_path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    subtitle_filter = (
        f"subtitles='{escaped_srt}':force_style="
        "'FontName=Arial,FontSize=22,PrimaryColour=&H00FFFFFF,"
        "BackColour=&H88000000,BorderStyle=3,Outline=0,Shadow=0,"
        "Alignment=2,MarginV=34,MarginL=32,MarginR=32'"
    )
    try:
        subprocess.run(
            [
                _ffmpeg(), "-y", "-i", video_path, "-vf", subtitle_filter,
                "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart", output_path,
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        raise gr.Error("The speaking video was made, but subtitles could not be added.") from exc


def reply_in_text(question: str, history: list[dict] | None):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Write a question for her first.")
    if len(question) > 400:
        raise gr.Error("Please keep the question under 400 characters.")
    history = history or []
    context = history[-12:]

    if _arena_show_request(question, context):
        if not _arena_tokens.get("access_token"):
            response = "I can show you images from your Are.na boards once you connect Are.na above. Would you like to connect it now?"
            images = []
        else:
            images = _arena_images(_arena_search_terms(question, context))
            if images:
                response = "I found these in your Are.na boards. Tap an image to open its block. Which one would you like to look at more closely?"
            else:
                response = "I couldn’t find a matching image in your Are.na boards. Try naming a detail from the photograph."
        updated_history = [
            *context,
            {"role": "user", "content": question},
            {"role": "assistant", "content": "I searched the visitor’s Are.na image blocks and displayed the matching image when available."},
        ]
        response = _ensure_question_ending(response)
        audio_path = _elevenlabs_speech(response)
        yield _response_markup(response, 0), _arena_image_markup(images), updated_history, "", audio_path
        return

    if _is_favorite_song_question(question):
        track = _latest_spotify_track()
        if track and track.get("empty_library"):
            response = (
                "Your saved-songs shelf is empty for now, so I don’t have a favorite to borrow. "
                "Would you like to give me one?"
            )
            updated_history = [
                *context,
                {"role": "user", "content": question},
                {"role": "assistant", "content": "I’m waiting to borrow the visitor’s newest liked song."},
            ]
            yield _response_markup(response, 0), "", updated_history, "", _elevenlabs_speech(response)
            return
        if track is None:
            if _spotify_tokens.get("access_token"):
                response = (
                    "I couldn’t reach your saved songs just now. You can try again, or tell me "
                    "which song has been staying with you. What would you like to put on instead?"
                )
            else:
                response = (
                    "I haven’t met your Spotify library yet, so I can’t borrow your newest like. "
                    "Connect it above, or tell me the song yourself?"
                )
            updated_history = [
                *context,
                {"role": "user", "content": question},
                {"role": "assistant", "content": "I’m waiting to borrow the visitor’s newest liked song."},
            ]
            yield _response_markup(response, 0), "", updated_history, "", _elevenlabs_speech(response)
            return
        response = _spotify_favorite_reply(track)
        # Keep Spotify-derived metadata out of later LLM context and persistent memory.
        updated_history = [
            *context,
            {"role": "user", "content": question},
            {"role": "assistant", "content": "I borrowed the visitor’s newest liked song as a temporary favorite."},
        ]
        yield _response_markup(response, 0), _spotify_favorite_card(track), updated_history, "", _elevenlabs_speech(response)
        return

    reply = ""
    media_markup = ""
    for chunk in _artist_reply_stream(question, context):
        animate_from = len(reply)
        reply += chunk
        yield _response_markup(_visible_response(reply), animate_from), media_markup, history, question, None

    reply, music = _extract_music_metadata(reply)
    reply = reply.strip()
    if not reply:
        raise gr.Error("She did not return a reply. Please try again.")
    reply = _ensure_question_ending(reply)
    if music:
        media_markup = _music_card_markup(music)
    updated_history = [
        *context,
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
    yield _response_markup(reply, len(reply)), media_markup, updated_history, "", _elevenlabs_speech(reply)


def _visible_response(text: str) -> str:
    """Hide complete or partially streamed music metadata from the visible text."""
    marker = "[[MUSIC:"
    start = text.find(marker)
    if start >= 0:
        return text[:start].rstrip()
    for length in range(min(len(marker) - 1, len(text)), 0, -1):
        if marker.startswith(text[-length:]):
            return text[:-length].rstrip()
    return text


def _ensure_question_ending(text: str) -> str:
    text = text.strip()
    if text.endswith("?"):
        return text
    if text and not re.search(r"[.!…]$", text):
        text += "."
    return f"{text} What do you think about that?".strip()


def _extract_music_metadata(text: str) -> tuple[str, tuple[str, str] | None]:
    match = re.search(r"\[\[MUSIC:\s*([^|\]\n]+?)\s*\|\s*([^\]\n]+?)\s*\]\]", text)
    if not match:
        visible = re.sub(r"\[\[MUSIC:.*$", "", text, flags=re.DOTALL).strip()
        if re.search(r"\b(song|track|music|listening|looping)\b", visible, re.IGNORECASE):
            title_match = re.search(
                r"(?P<artist>[A-Z][\w&.'’]+(?:\s+[A-Z][\w&.'’]+){0,3})"
                r"\s*[-–—]\s*[\"“](?P<track>[^\"”]+)[\"”]",
                visible,
            )
            if title_match:
                artist = title_match.group("artist").strip()
                track = title_match.group("track").strip().rstrip(".,;:!? ")
                return visible, (artist, track)
        return visible, None
    visible = (text[:match.start()] + text[match.end():]).strip()
    return visible, (match.group(1).strip(), match.group(2).strip())


def _music_card_markup(music: tuple[str, str] | None) -> str:
    if not music:
        return ""
    artist_raw, track_raw = music
    artist = html.escape(artist_raw)
    track = html.escape(track_raw)
    search_url = html.escape(
        f"https://music.apple.com/us/search?term={quote_plus(f'{artist_raw} {track_raw}')}",
        quote=True,
    )
    return (
        f'<div class="music-presentation" data-artist="{artist}" data-track="{track}">'
        '<div class="music-card">'
        f'<img class="music-cover" alt="Album cover for {track} by {artist}">'
        '<div class="music-caption">'
        f'<strong>{track}</strong><span>{artist}</span><span class="music-album"></span>'
        f'<a class="music-link" href="{search_url}" target="_blank" rel="noopener noreferrer">'
        'Open in Apple Music ↗</a>'
        '</div></div></div>'
    )


def _response_markup(text: str, animate_from: int = 0) -> str:
    text = text.replace("*", "")
    safe_text = html.escape(text)
    letters = []
    word = []

    def flush_word() -> None:
        if word:
            letters.append(f'<span class="word">{"".join(word)}</span>')
            word.clear()

    for index, char in enumerate(text):
        if char == "\n":
            flush_word()
            letters.append("<br>")
            continue
        if char.isspace():
            flush_word()
            letters.append(" ")
            continue
        content = html.escape(char)
        if index >= animate_from:
            delay = min((index - animate_from) * 0.008, 0.16)
            word.append(
                f'<span class="letter" aria-hidden="true" style="animation-delay:{delay:.3f}s">'
                f"{content}</span>"
            )
        else:
            word.append(f'<span class="letter-static" aria-hidden="true">{content}</span>')
    flush_word()
    return (
        '<div id="word-stream" role="status" aria-live="polite">'
        f'<span class="sr-only">{safe_text}</span>'
        f'<span class="stream-letters" aria-hidden="true">{"".join(letters)}</span>'
        '</div>'
    )


def generate_lipsync(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter a short line for the lip-sync test.")
    if len(text) > 400:
        raise gr.Error("Please keep the test line under 400 characters.")

    audio_path = _text_to_wav(text)
    rendered_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    subtitle_path = tempfile.NamedTemporaryFile(suffix=".srt", delete=False).name
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    succeeded = False
    try:
        # Import MLX only after the reply exists so the idle page itself loads
        # in headless previews that do not expose Apple's Metal GPU.
        try:
            from musetalk_avatar_core import avatar

            avatar.render_video(
                DEFAULT_VIDEO,
                audio_path,
                rendered_path,
                batch_size=8,
                bbox_shift=0,
                extra_margin=10,
            )
        except RuntimeError as exc:
            if "No Metal device available" in str(exc):
                raise gr.Error(
                    "Lip-sync needs your Mac's Apple GPU. Launch "
                    "test-avatar.command from Finder or Terminal on your Mac."
                ) from exc
            raise
        _write_timed_subtitles(text, audio_path, subtitle_path)
        _burn_subtitles(rendered_path, subtitle_path, output_path)
        succeeded = True
    finally:
        for temporary_file in (audio_path, rendered_path, subtitle_path):
            Path(temporary_file).unlink(missing_ok=True)
        if not succeeded:
            Path(output_path).unlink(missing_ok=True)
    return output_path


with gr.Blocks(
    title="An unfinished artist",
    css=_artist_font_css(),
) as demo:
    gr.HTML("""
    <style>
      html, body, #root, .gradio-container {
        width: 100% !important;
        height: 100% !important;
        min-height: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        background: #f4effd !important;
      }
      .gradio-container { max-width: none !important; position: relative !important; }
      /* Keep the interaction visual: no generation bars, loaders, or ETA labels. */
      .progress-bar, .progress-text, .eta-bar-wrap, .loader,
      [data-testid="progress-bar"], [data-testid="loading"] {
        display: none !important;
        visibility: hidden !important;
      }
      #artist-video {
        position: fixed !important;
        inset: 0 !important;
        z-index: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        border: 0 !important;
        background: #f4effd !important;
        pointer-events: none !important;
      }
      #artist-video > div { width: 100% !important; height: 100% !important; }
      #artist-video button, #artist-video a { display: none !important; }
      #artist-video video {
        position: absolute !important;
        inset: 0 !important;
        width: 100% !important;
        height: 100% !important;
        max-height: none !important;
        object-fit: cover !important;
      }
      #video-wash {
        position: fixed !important;
        inset: 0 !important;
        z-index: 1 !important;
        width: 100vw !important;
        height: 100vh !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        pointer-events: none !important;
        background: linear-gradient(
          180deg,
          rgba(244, 239, 253, 0.62),
          rgba(237, 244, 239, 0.42) 52%,
          rgba(244, 239, 253, 0.34)
        ) !important;
      }
      #music-card {
        position: fixed !important;
        inset: 0 !important;
        z-index: 2 !important;
        width: 100vw !important;
        height: 100vh !important;
        margin: 0 !important;
        padding: 0 !important;
        pointer-events: none !important;
      }
      #music-card:empty { display: none !important; }
      #spotify-status {
        position: fixed !important;
        top: 18px !important;
        right: 22px !important;
        z-index: 4 !important;
        width: auto !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        background: transparent !important;
        color: #30233b !important;
        font-size: 0.82rem !important;
        letter-spacing: 0.01em !important;
      }
      .spotify-status { display: flex; align-items: center; gap: 10px; }
      .spotify-status a { color: #30233b !important; text-decoration: underline !important; }
      #artist-audio {
        position: fixed !important; right: 18px !important; bottom: 86px !important;
        z-index: 4 !important; width: min(320px, calc(100vw - 36px)) !important;
        margin: 0 !important; padding: 4px 8px !important;
        background: rgba(244,239,253,.88) !important; backdrop-filter: blur(10px) !important;
      }
      #artist-audio audio { width: 100% !important; height: 38px !important; }
      .service-divider { opacity: 0.55; }
      .arena-presentation {
        position: absolute !important; inset: 0 !important; display: flex !important;
        align-items: center !important; justify-content: center !important; gap: 18px !important;
        padding: 12vh 5vw 14vh !important; box-sizing: border-box !important;
        pointer-events: none !important;
      }
      .arena-image-card {
        display: flex !important; flex-direction: column !important; align-items: center !important;
        gap: 8px !important; max-width: min(42vw, 420px) !important; max-height: 68vh !important;
        color: #30233b !important; text-decoration: none !important; pointer-events: auto !important;
        background: rgba(244,239,253,.9) !important; padding: 8px !important;
      }
      .arena-image-card img { max-width: 100% !important; max-height: 58vh !important; object-fit: contain !important; }
      .arena-image-card span { font-size: .85rem !important; text-align: center !important; }
      body:has(.arena-presentation) #artist-video video { visibility: hidden !important; }
      body:has(.arena-presentation) #video-wash { background: #f4effd !important; }
      .music-presentation {
        position: absolute !important;
        inset: 0 !important;
        display: grid !important;
        place-items: center !important;
        pointer-events: none !important;
      }
      .music-card {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        gap: 12px !important;
        width: min(82vw, 520px) !important;
        text-align: center !important;
        color: #20172a !important;
        pointer-events: auto !important;
        transform: translateY(2vh) !important;
      }
      .music-cover {
        display: block !important;
        width: min(56vw, 50vh, 420px) !important;
        height: min(56vw, 50vh, 420px) !important;
        object-fit: cover !important;
        background: linear-gradient(135deg, #ddd2ee, #f4effd 48%, #b8a5cf) !important;
        box-shadow: 0 18px 70px rgba(32, 23, 42, 0.24) !important;
      }
      .music-caption {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        gap: 3px !important;
        padding: 8px 18px 12px !important;
        background: rgba(244, 239, 253, 0.84) !important;
        backdrop-filter: blur(12px) !important;
        color: #20172a !important;
      }
      .music-caption strong, .music-caption span { color: #20172a !important; }
      .music-caption strong { font-size: 1.3rem !important; font-weight: 500 !important; }
      .music-caption span { font-size: 1rem !important; }
      .music-caption .music-album { opacity: 0.74 !important; font-size: 0.9rem !important; }
      .music-caption a {
        margin-top: 5px !important;
        color: #6B3FA0 !important;
        pointer-events: auto !important;
        text-decoration: underline !important;
      }
      body:has(.music-presentation[data-cover-ready="true"]) #artist-video video { visibility: hidden !important; }
      body:has(.music-presentation[data-cover-ready="true"]) #video-wash {
        background: #f4effd !important;
      }
      body:has(.music-presentation[data-cover-ready="true"]) #word-stream {
        inset: 2vh 5vw auto !important;
        font-size: clamp(1.1rem, 2.2vw, 2.25rem) !important;
        line-height: 1.05 !important;
      }
      body:has(.music-presentation[data-cover-ready="true"]) .music-card {
        transform: translateY(5vh) !important;
      }
      #reply-text {
        position: fixed !important;
        z-index: 2 !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        overflow: visible !important;
        pointer-events: none !important;
      }
      #word-stream {
        position: absolute !important;
        inset: 3vh 5vw 104px !important;
        display: flex !important;
        align-items: flex-start !important;
        justify-content: flex-start !important;
        overflow: visible !important;
        padding: 0 !important;
        color: #6B3FA0 !important;
        font-size: clamp(1.45rem, 3.8vw, 3.6rem) !important;
        line-height: 1.08 !important;
        letter-spacing: -0.04em !important;
        overflow-wrap: normal !important;
        word-break: normal !important;
        text-wrap: pretty !important;
        text-shadow: 0 1px 10px rgba(255, 255, 255, 0.82),
                     0 0 24px rgba(255, 255, 255, 0.48) !important;
        animation: none !important;
      }
      .stream-letters {
        display: block !important;
        width: 100% !important;
        max-width: 1160px !important;
        margin: 0 auto !important;
        color: #6B3FA0 !important;
      }
      .word {
        display: inline-block !important;
        white-space: nowrap !important;
        color: #6B3FA0 !important;
      }
      .letter, .letter-static {
        position: relative !important;
        display: inline-block !important;
        color: #6B3FA0 !important;
      }
      .letter {
        animation: letter-scale 280ms cubic-bezier(0.2, 0.7, 0.25, 1) both;
        will-change: transform, opacity;
      }
      @keyframes letter-scale {
        from { opacity: 0; transform: scale(0.15); }
        to { opacity: 1; transform: scale(1); }
      }
      .sr-only {
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        padding: 0 !important;
        margin: -1px !important;
        overflow: hidden !important;
        clip: rect(0, 0, 0, 0) !important;
        white-space: nowrap !important;
        border: 0 !important;
      }
      @keyframes response-arrive {
        from { opacity: 0; transform: scale(0.985); }
        to { opacity: 1; transform: scale(1); }
      }
      #question-row {
        position: fixed !important;
        z-index: 3 !important;
        display: flex !important;
        flex-flow: row nowrap !important;
        align-items: stretch !important;
        left: 50% !important;
        bottom: 22px !important;
        transform: translateX(-50%) !important;
        width: min(620px, calc(100vw - 32px)) !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        gap: 10px !important;
        padding: 8px !important;
        background: rgba(244, 239, 253, 0.72) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(17, 17, 17, 0.12) !important;
        border-radius: 0 !important;
      }
      #question-row textarea {
        color: #111 !important;
        caret-color: #111 !important;
        background: #fff !important;
        border: 0 !important;
        box-shadow: none !important;
        font-size: 1.05rem !important;
      }
      #question-row textarea::placeholder {
        color: #111 !important;
        opacity: 1 !important;
      }
      #question-row > div:first-child {
        flex: 1 1 0 !important;
        width: auto !important;
        min-width: 0 !important;
        background: #fff !important;
      }
      #question-row button {
        flex: 0 0 104px !important;
        width: 104px !important;
        min-width: 104px !important;
        color: #f4effd !important;
        background: #111 !important;
        border: 1px solid #111 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
      }
      footer { display: none !important; }
      @media (max-width: 600px) {
        #word-stream { inset: 3vh 5vw 94px !important; font-size: clamp(1.35rem, 6.2vw, 2.25rem) !important; }
        body:has(.music-presentation[data-cover-ready="true"]) #word-stream {
          inset: 2vh 5vw auto !important;
          font-size: clamp(1.05rem, 3.1vw, 1.5rem) !important;
          line-height: 1.05 !important;
        }
        .music-cover { width: min(62vw, 40vh, 360px) !important; height: min(62vw, 40vh, 360px) !important; }
        #question-row { bottom: 14px !important; }
        #spotify-status { top: 12px !important; right: 14px !important; font-size: 0.75rem !important; }
        #artist-audio { right: 12px !important; bottom: 76px !important; width: min(280px, calc(100vw - 24px)) !important; }
        .arena-presentation { flex-direction: column !important; gap: 8px !important; padding: 9vh 5vw 13vh !important; }
        .arena-image-card { max-width: min(88vw, 420px) !important; max-height: 38vh !important; }
        .arena-image-card img { max-height: 31vh !important; }
      }
      @media (prefers-reduced-motion: reduce) { .letter { animation: none !important; } }
    </style>
    """)
    conversation_history = gr.State([])
    spotify_status = gr.HTML(_spotify_status_markup(), elem_id="spotify-status")
    video = gr.Video(
        value=DEFAULT_VIDEO,
        label=None,
        show_label=False,
        autoplay=True,
        loop=True,
        interactive=False,
        elem_id="artist-video",
    )
    reply = gr.HTML(
        _response_markup(WELCOME_TEXT),
        elem_id="reply-text",
    )
    music_card = gr.HTML("", elem_id="music-card")
    voice_audio = gr.Audio(
        label=None,
        show_label=False,
        interactive=False,
        autoplay=True,
        elem_id="artist-audio",
    )
    gr.HTML(
        '<div aria-hidden="true"></div>',
        elem_id="video-wash",
    )
    with gr.Row(elem_id="question-row"):
        question = gr.Textbox(
            placeholder="Ask me a question",
            show_label=False,
            lines=1,
            max_lines=3,
            max_length=400,
            container=False,
        )
        send = gr.Button("Ask", variant="primary")
    gr.on(
        triggers=[send.click, question.submit],
        fn=reply_in_text,
        inputs=[question, conversation_history],
        outputs=[reply, music_card, conversation_history, question, voice_audio],
        show_progress="hidden",
        stream_every=0.05,
        trigger_mode="once",
        concurrency_id="artist-reply",
        concurrency_limit=1,
    )
    demo.load(
        fn=None,
        inputs=None,
        outputs=None,
        show_progress="hidden",
        js="""() => {
          const root = document.querySelector('#artist-video');
          const keepLooping = () => {
            const video = root?.querySelector('video');
            if (!video) return;
            video.loop = true;
            video.muted = true;
            video.defaultMuted = true;
            video.autoplay = true;
            video.playsInline = true;
            video.controls = false;
            if (video.paused) video.play().catch(() => {});
          };
          keepLooping();
          if (root) new MutationObserver(keepLooping).observe(root, {childList: true, subtree: true});
          const musicRoot = document.querySelector('#music-card');
          const resolveMusic = async () => {
            const card = musicRoot?.querySelector('.music-presentation');
            if (!card || card.dataset.resolving === 'true' || card.dataset.coverReady === 'true') return;
            card.dataset.resolving = 'true';
            const artist = card.dataset.artist || '';
            const track = card.dataset.track || '';
            const params = new URLSearchParams({term: artist + ' ' + track, entity: 'song', limit: '8', country: 'us'});
            try {
              const response = await fetch('https://itunes.apple.com/search?' + params.toString());
              if (!response.ok) throw new Error('Music search unavailable');
              const payload = await response.json();
              const normalize = value => String(value || '').toLowerCase().replace(/[^a-z0-9]/g, '');
              const wantArtist = normalize(artist);
              const wantTrack = normalize(track);
              const item = (payload.results || []).find(result => {
                const foundArtist = normalize(result.artistName);
                const foundTrack = normalize(result.trackName);
                return (foundArtist === wantArtist || foundArtist.includes(wantArtist) || wantArtist.includes(foundArtist)) &&
                  foundTrack === wantTrack;
              });
              if (!item?.artworkUrl100) { card.remove(); return; }
              const image = card.querySelector('.music-cover');
              const link = card.querySelector('.music-link');
              const album = card.querySelector('.music-album');
              image.onload = () => { card.dataset.coverReady = 'true'; };
              image.onerror = () => { card.remove(); };
              image.src = item.artworkUrl100.replace(/^http:/, 'https:').replace(new RegExp('/[0-9]+x[0-9]+bb'), '/800x800bb');
              if (item.trackViewUrl && link) link.href = item.trackViewUrl;
              if (item.collectionName && album) album.textContent = item.collectionName;
            } catch (error) {
              card.dataset.resolving = 'false';
            }
          };
          if (musicRoot) {
            new MutationObserver(resolveMusic).observe(musicRoot, {childList: true, subtree: true});
            resolveMusic();
          }
          return [];
        }""",
    )
    demo.load(
        fn=_spotify_status_markup,
        inputs=None,
        outputs=[spotify_status],
        show_progress="hidden",
    )


spotify_app = GradioApp()


@spotify_app.get("/voice/setup")
def voice_setup():
    return _voice_setup_page()


@spotify_app.get("/arena/connect")
def arena_connect():
    if not ARENA_CLIENT_ID:
        return _arena_setup_page()
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _arena_lock:
        for old_state, (_, expires_at) in list(_arena_pending.items()):
            if expires_at <= now:
                _arena_pending.pop(old_state, None)
        if len(_arena_pending) >= 10:
            _arena_pending.pop(next(iter(_arena_pending)))
        _arena_pending[state] = (verifier, now + 600)
    query = urlencode({
        "client_id": ARENA_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": _arena_callback_uri(),
        "scope": "read",
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    })
    return RedirectResponse(f"https://www.are.na/oauth/authorize?{query}", status_code=303)


@spotify_app.get("/arena/callback")
def arena_callback(request: Request):
    state = request.query_params.get("state", "")
    code = request.query_params.get("code", "")
    if request.query_params.get("error"):
        return _arena_setup_page("Are.na authorization was cancelled or declined.")
    with _arena_lock:
        pending = _arena_pending.pop(state, None)
    if not pending or pending[1] <= time.monotonic() or not code:
        return _arena_setup_page("The Are.na authorization expired. Please start again.")
    try:
        response = httpx.post(
            "https://api.are.na/v3/oauth/token",
            data={
                "client_id": ARENA_CLIENT_ID,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": _arena_callback_uri(),
                "code_verifier": pending[0],
            },
            timeout=httpx.Timeout(10, connect=3),
        )
        response.raise_for_status()
        payload = response.json()
        if "read" not in str(payload.get("scope", "read")).split():
            return _arena_setup_page("Are.na did not grant read-only access. Please try connecting again.")
    except (httpx.HTTPError, ValueError):
        return _arena_setup_page("Are.na could not complete the connection. Check the redirect URI and try again.")
    token = str(payload.get("access_token", ""))
    if not token:
        return _arena_setup_page("Are.na did not return an access token. Please try connecting again.")
    with _arena_lock:
        _arena_tokens.clear()
        _arena_tokens["access_token"] = token
    return RedirectResponse("/", status_code=303)


@spotify_app.get("/arena/disconnect")
def arena_disconnect():
    with _arena_lock:
        _arena_tokens.clear()
        _arena_pending.clear()
    return RedirectResponse("/", status_code=303)


@spotify_app.get("/spotify/connect")
def spotify_connect():
    if not SPOTIFY_CLIENT_ID:
        return _spotify_setup_page()
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _spotify_lock:
        for old_state, (_, expires_at) in list(_spotify_pending.items()):
            if expires_at <= now:
                _spotify_pending.pop(old_state, None)
        if len(_spotify_pending) >= 10:
            _spotify_pending.pop(next(iter(_spotify_pending)))
        _spotify_pending[state] = (verifier, now + 600)
    query = urlencode({
        "client_id": SPOTIFY_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": _spotify_callback_uri(),
        "scope": SPOTIFY_SCOPE,
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    })
    return RedirectResponse(f"https://accounts.spotify.com/authorize?{query}", status_code=303)


@spotify_app.get("/spotify/callback")
def spotify_callback(request: Request):
    state = request.query_params.get("state", "")
    code = request.query_params.get("code", "")
    if request.query_params.get("error"):
        return _spotify_setup_page("Spotify authorization was cancelled or declined.")
    with _spotify_lock:
        pending = _spotify_pending.pop(state, None)
    if not pending or pending[1] <= time.monotonic() or not code:
        return _spotify_setup_page("The Spotify authorization expired. Please start again.")
    try:
        token_payload = _spotify_exchange_code(code, pending[0])
    except (httpx.HTTPError, ValueError):
        return _spotify_setup_page("Spotify could not complete the connection. Check the redirect URI and try again.")
    with _spotify_lock:
        _spotify_tokens.clear()
        _spotify_tokens.update({
            "access_token": str(token_payload.get("access_token", "")),
            "refresh_token": str(token_payload.get("refresh_token", "")),
            "expires_at": time.monotonic() + float(token_payload.get("expires_in", 3600)),
        })
    return RedirectResponse("/", status_code=303)


@spotify_app.get("/spotify/disconnect")
def spotify_disconnect():
    with _spotify_lock:
        _spotify_tokens.clear()
        _spotify_pending.clear()
    return RedirectResponse("/", status_code=303)


def main():
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=port,
        show_error=True,
        _app=spotify_app,
    )


if __name__ == "__main__":
    main()
