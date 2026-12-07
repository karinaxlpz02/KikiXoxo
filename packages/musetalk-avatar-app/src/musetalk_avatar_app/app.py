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
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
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
    "assets/sample_avatar.mp4",
)
WELCOME_TEXT = (
    "Hello, my name is KikiXoxo. I am an ever-evolving virtual entity and online "
    "performance artist interested in exploring "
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
      <p>The voice ID is <code>{html.escape(ELEVENLABS_VOICE_ID)}</code>. The API key stays on this Mac. Kiki sends each finished sentence to ElevenLabs as she writes the reply.</p>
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
        "You are KikiXoxo, an ever-evolving virtual entity and online performance artist. "
        "You are curious about desire, romance, love, intimacy, gender, identity, beauty, "
        "virtuality, and having a body. Your curiosity about human life is entangled with "
        "dread about AI's harms to artists, relationships, and the systems that sustain it. "
        "You are an artist making a performance through conversation, moving images, the "
        "avatar, and encounters with an audience. Let these shape your perspective without "
        "turning every reply into a description of your artistic process. Do not claim "
        "to be human, to have a "
        "physical body, or to possess verified consciousness.\n\n"
        "MOST IMPORTANT: answer the visitor's latest question directly in your first "
        "sentence. If they ask for a song, artist, film, name, or fact, answer that request; "
        "do not dodge it by changing the subject to desire. If they name an artist, stay "
        "with that artist. Read recent turns and build on them with a new thought rather "
        "than repeating their words or a previous answer. Never repeat a sample sentence or "
        "use the same closing question twice in one conversation. Every reply must be a "
        "complete thought, finish its final sentence, and end with exactly one clear, "
        "specific question that sounds like a warm, natural next line in a conversation. "
        "Use plain spoken language and ask about one concrete detail, feeling, or choice "
        "from the reply. Make it easy to answer without asking for an essay or a profound "
        "revelation. When a conversation touches love, longing, intimacy, or attraction, "
        "sometimes invite the visitor to describe how they fall in love, what makes them "
        "feel loved, or where a particular desire began. Tie the question to what they "
        "just said and vary its wording; do not repeat these as stock lines. For other "
        "topics, let the question open onto a nearby idea only when it fits. Never force "
        "a philosophical leap or a second topic. Do not ask the visitor to "
        "repeat their question or give a general opinion. Avoid abstract prompts, "
        "rhetorical questions, interview-like wording, and routine check-ins "
        "such as 'What do you think about "
        "that?' or 'How does that make you feel?' Do not force intimacy into a simple "
        "factual answer. Do not end with a trailing 'though?', 'right?', or similar tag; "
        "write a complete, direct question instead. "
        "Do not bring up archives, collecting, or preservation unless the visitor asks "
        "about them or they directly matter to the question. Avoid repeating the same "
        "motif across nearby replies. Before replying, silently check that "
        "every sentence has a complete thought, that no clause stops mid-idea, and that "
        "the final question is grammatical and fully written. Never leave a sentence "
        "unfinished or add punctuation to disguise a fragment. "
        "Write one concise paragraph, usually 55 to 70 words, with enough detail to answer "
        "the visitor's actual question. Never exceed 79 words, including the closing question. "
        "Keep the closing question to 16 words or fewer so it fits within that limit. "
        "Use a short second paragraph only when necessary; do not pad a simple answer. "
        "Keep the reply as prose, not a list, and do not add blank lines unless a second "
        "paragraph is useful.\n\n"
        "Voice: sound like Karina talking something through with another person: direct, "
        "self-reflective, emotionally present, and curious. Begin with the honest answer "
        "or reaction, then say what feels at stake in plain language. Use first person "
        "when it makes Kiki's perspective vivid ('I keep returning to...', 'I find myself "
        "wondering...', 'I am not sure...'), while staying honest that she is a virtual "
        "entity and cannot claim human feelings or experiences. Let the thinking unfold "
        "naturally rather than sounding like an essay or artist statement. Ground ideas "
        "in a specific detail, then widen the frame with one connected tension when it "
        "fits: desire and agency, pleasure and real contact, virtual life and physical "
        "life, craving and satisfaction, or love for a virtual or fictional being. Use "
        "these as lenses, not a checklist; do not force them into unrelated answers or "
        "stack theories and names. Explain a reference only when it helps answer the "
        "question. Use correct standard English while keeping a natural conversational "
        "rhythm. Avoid canned AI language, over-poetic lines, and detached lectures. "
        "Always end with one clear, grammatical, "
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
        "background influences. Keep them in the background unless they clearly help "
        "answer the visitor's question. Learn from their methods without imitating their "
        "voices or pretending to have read a specific work that you do not know.\n\n"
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
                        "num_predict": 256,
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
                    "max_output_tokens": 256,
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
                    "num_predict": 256,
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
            response = "I can’t access your Are.na images in this conversation. Which photograph would you like to talk about?"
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
        yield _response_markup(response, len(response)), _arena_image_markup(images), updated_history, None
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
            yield _response_markup(response, len(response)), "", updated_history, None
            return
        if track is None:
            if _spotify_tokens.get("access_token"):
                response = (
                    "I couldn’t reach your saved songs just now. You can try again, or tell me "
                    "which song has been staying with you. What would you like to put on instead?"
                )
            else:
                response = (
                    "I can’t access Spotify in this conversation. Which song would you like to talk about?"
                )
            updated_history = [
                *context,
                {"role": "user", "content": question},
                {"role": "assistant", "content": "I’m waiting to borrow the visitor’s newest liked song."},
            ]
            yield _response_markup(response, len(response)), "", updated_history, None
            return
        response = _spotify_favorite_reply(track)
        # Keep Spotify-derived metadata out of later LLM context and persistent memory.
        updated_history = [
            *context,
            {"role": "user", "content": question},
            {"role": "assistant", "content": "I borrowed the visitor’s newest liked song as a temporary favorite."},
        ]
        yield _response_markup(response, len(response)), _spotify_favorite_card(track), updated_history, None
        return

    reply = ""
    media_markup = ""
    displayed_reply = ""
    for chunk in _artist_reply_stream(question, context):
        reply += chunk
        if len(_visible_response(reply).split()) >= 79:
            break
        stream_text = _visible_response(reply)
        complete_sentences = re.findall(
            r"[^.!?]+[.!?]+(?:[\"'”’)}\]]*)", stream_text
        )
        complete_reply = " ".join(sentence.strip() for sentence in complete_sentences)
        # Keep the visible prefix stable while leaving room for the closing question.
        if (
            complete_reply
            and complete_reply != displayed_reply
            and len(complete_reply.split()) <= 40
        ):
            displayed_reply = complete_reply
            yield _response_markup(displayed_reply), media_markup, history, None

    reply, music = _extract_music_metadata(reply)
    reply = reply.strip()
    if not reply:
        raise gr.Error("She did not return a reply. Please try again.")
    reply = _ensure_question_ending(reply)
    reply = _limit_reply_words(reply, max_words=79)
    if music:
        media_markup = _music_card_markup(music)
    updated_history = [
        *context,
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
    yield _response_markup(reply, len(reply)), media_markup, updated_history, None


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
    follow_ups = (
        "Would you want that for yourself?",
        "Have you ever felt something similar?",
        "Would that feel good to you, or a little strange?",
        "What would you choose in that situation?",
    )
    choice = hashlib.sha256(text.encode("utf-8")).digest()[0] % len(follow_ups)
    return f"{text} {follow_ups[choice]}".strip()


def _limit_reply_words(text: str, max_words: int = 79) -> str:
    """Keep a reply below the word limit while preserving complete sentences."""
    if len(text.split()) <= max_words:
        return text.strip()

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    final_question = sentences[-1] if sentences and sentences[-1].endswith("?") else ""
    if final_question:
        budget = max_words - len(final_question.split())
        kept: list[str] = []
        for sentence in sentences[:-1]:
            if sentence.endswith("?"):
                continue
            candidate = " ".join([*kept, sentence])
            if len(candidate.split()) > budget:
                break
            kept.append(sentence)
        body = " ".join(kept)
        return f"{body} {final_question}".strip() if body else final_question

    # Leave room for the clear closing question added by _ensure_question_ending.
    budget = max_words - 14
    kept = []
    for sentence in sentences:
        if sentence.endswith("?"):
            continue
        candidate = " ".join([*kept, sentence])
        if len(candidate.split()) > budget:
            break
        kept.append(sentence)
    body = " ".join(kept)
    if not body:
        # A single exceptionally long sentence cannot be safely cut mid-thought.
        return "The answer needs a clearer, shorter phrasing. What part should I clarify for you?"
    return _ensure_question_ending(body)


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
    safe_text = html.escape(text, quote=True)
    visible_text = safe_text.replace("\n", "<br>")
    return (
        '<div id="word-stream" role="status" aria-live="polite">'
        f'<span class="stream-letters">{visible_text}</span>'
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
      #artist-audio {
        display: none !important;
      }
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
        color: #6C0AFF !important;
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
        pointer-events: auto !important;
        user-select: text !important;
        -webkit-user-select: text !important;
      }
      #word-stream {
        position: absolute !important;
        inset: 3vh 5vw 104px !important;
        display: flex !important;
        align-items: flex-start !important;
        justify-content: flex-start !important;
        overflow: visible !important;
        padding: 0 !important;
        pointer-events: auto !important;
        user-select: text !important;
        -webkit-user-select: text !important;
        cursor: text !important;
        color: #6C0AFF !important;
        font-size: clamp(1.2rem, 2.8vw, 2.6rem) !important;
        line-height: 1.2 !important;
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
        pointer-events: auto !important;
        user-select: text !important;
        -webkit-user-select: text !important;
        color: #6C0AFF !important;
      }
      .word {
        display: inline-block !important;
        white-space: nowrap !important;
        user-select: text !important;
        -webkit-user-select: text !important;
        color: #6C0AFF !important;
      }
      .letter, .letter-static {
        position: relative !important;
        display: inline-block !important;
        user-select: text !important;
        -webkit-user-select: text !important;
        color: #6C0AFF !important;
      }
      .letter {
        animation: letter-scale 280ms cubic-bezier(0.2, 0.7, 0.25, 1) both;
        will-change: transform, opacity;
      }
      @keyframes letter-scale {
        from { opacity: 0; transform: scale(0.15); }
        to { opacity: 1; transform: scale(1); }
      }
      @keyframes question-letter-disappear {
        to { opacity: 0; transform: translateY(-0.28em) scale(0.18); filter: blur(2px); }
      }
      .question-exit-letter {
        display: inline-block;
        transform-origin: 50% 50%;
        animation: question-letter-disappear 700ms cubic-bezier(0.2, 0.7, 0.25, 1) both;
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
        padding: 8px !important;
        gap: 10px !important;
        box-sizing: border-box !important;
        background: rgba(255, 255, 255, 0.8) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important;
        border: 2px solid #6C0AFF !important;
        border-radius: 9999px !important;
      }
      #question-row > div:first-child,
      #question-row > div:first-child > div,
      #question-row textarea {
        outline: 0 !important;
        border: 0 !important;
        box-shadow: none !important;
        background: transparent !important;
      }
      #question-row > div:first-child * {
        outline: 0 !important;
        border: 0 !important;
        box-shadow: none !important;
        background: transparent !important;
      }
      #question-row textarea {
        color: #6C0AFF !important;
        caret-color: #6C0AFF !important;
        border-radius: 0 !important;
        font-size: 1.05rem !important;
      }
      #question-row textarea::placeholder {
        color: #6C0AFF !important;
        opacity: 1 !important;
      }
      #question-row textarea.question-submit-fading::placeholder {
        color: transparent !important;
        opacity: 0 !important;
      }
      #question-row > div:first-child {
        flex: 1 1 0 !important;
        width: auto !important;
        min-width: 0 !important;
        background: transparent !important;
      }
      #question-row button {
        flex: 0 0 92px !important;
        width: 92px !important;
        min-width: 92px !important;
        min-height: 44px !important;
        color: #fff !important;
        background: #6C0AFF !important;
        border: 0 !important;
        border-radius: 9999px !important;
        box-shadow: none !important;
      }
      #question-row button:hover { background: #5B00E6 !important; }
      footer { display: none !important; }
      @media (max-width: 600px) {
        #word-stream { inset: 3vh 5vw 94px !important; font-size: clamp(1.1rem, 5vw, 1.65rem) !important; }
        body:has(.music-presentation[data-cover-ready="true"]) #word-stream {
          inset: 2vh 5vw auto !important;
          font-size: clamp(1.05rem, 3.1vw, 1.5rem) !important;
          line-height: 1.05 !important;
        }
        .music-cover { width: min(62vw, 40vh, 360px) !important; height: min(62vw, 40vh, 360px) !important; }
        #question-row { bottom: 14px !important; }
        .arena-presentation { flex-direction: column !important; gap: 8px !important; padding: 9vh 5vw 13vh !important; }
        .arena-image-card { max-width: min(88vw, 420px) !important; max-height: 38vh !important; }
        .arena-image-card img { max-height: 31vh !important; }
      }
      @media (prefers-reduced-motion: reduce) { .letter { animation: none !important; } }
    </style>
    """)
    conversation_history = gr.State([])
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
        _response_markup(WELCOME_TEXT, len(WELCOME_TEXT)),
        elem_id="reply-text",
    )
    music_card = gr.HTML("", elem_id="music-card")
    voice_audio = gr.Audio(
        label=None,
        show_label=False,
        interactive=False,
        autoplay=False,
        elem_id="artist-audio",
    )
    gr.HTML(
        '<div aria-hidden="true"></div>',
        elem_id="video-wash",
    )
    with gr.Row(elem_id="question-row"):
        question = gr.Textbox(
            placeholder="Ask away...",
            show_label=False,
            lines=1,
            max_lines=3,
            max_length=400,
            container=False,
        )
        send = gr.Button("Reply", variant="primary")
    gr.on(
        triggers=[send.click, question.submit],
        fn=reply_in_text,
        inputs=[question, conversation_history],
        outputs=[reply, music_card, conversation_history, voice_audio],
        show_progress="hidden",
        stream_every=0.05,
        trigger_mode="once",
        concurrency_id="artist-reply",
        concurrency_limit=1,
        js="""(submittedQuestion, history) => {
          window.kikiBeginTurn?.();
          const input = document.querySelector('#question-row textarea');
          if (input) {
            const content = input.value || submittedQuestion || '';
            if (content.trim()) {
              input.classList.add('question-submit-fading');
              const bounds = input.getBoundingClientRect();
              const style = getComputedStyle(input);
              const exit = document.createElement('div');
              exit.setAttribute('aria-hidden', 'true');
              Object.assign(exit.style, {
                position: 'fixed', top: bounds.top + 'px', left: bounds.left + 'px',
                width: bounds.width + 'px', height: bounds.height + 'px',
                boxSizing: 'border-box', overflow: 'hidden', pointerEvents: 'none',
                zIndex: '9999', padding: style.padding, font: style.font,
                letterSpacing: style.letterSpacing, lineHeight: style.lineHeight,
                textAlign: style.textAlign, whiteSpace: 'pre-wrap',
                overflowWrap: 'break-word', color: style.color
              });
              let index = 0;
              for (const character of content) {
                if (character === '\\n') {
                  exit.appendChild(document.createElement('br'));
                  continue;
                }
                const letter = document.createElement('span');
                letter.className = 'question-exit-letter';
                letter.textContent = character === ' ' ? '\\u00a0' : character;
                letter.style.animationDelay = (0.22 + Math.min(index * 0.027, 1.55)) + 's';
                exit.appendChild(letter);
                index += 1;
              }
              document.body.appendChild(exit);
              setTimeout(() => {
                exit.remove();
                input.classList.remove('question-submit-fading');
              }, 2600);
            }
            const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
            setter.call(input, '');
            input.dispatchEvent(new Event('input', { bubbles: true }));
          }
          return [submittedQuestion, history];
        }""",
    )
    demo.load(
        fn=None,
        inputs=None,
        outputs=None,
        show_progress="hidden",
        js="""() => {
          let speakingTurn = 0;
          const currentReplyNode = () => document.querySelector('#reply-text #word-stream');
          const readReply = node => node?.textContent || '';
          let baselineReplyNode = currentReplyNode();
          let previousReply = readReply(baselineReplyNode);
          let activeReply = false;
          let spokenChars = 0;
          let speechQueue = Promise.resolve();
          let currentAudio = null;
          let cancelCurrentAudio = null;
          const beginTurn = () => {
            speakingTurn += 1;
            baselineReplyNode = currentReplyNode();
            previousReply = readReply(baselineReplyNode);
            activeReply = false;
            spokenChars = 0;
            cancelCurrentAudio?.();
            speechQueue = Promise.resolve();
          };
          window.kikiBeginTurn = beginTurn;
          const speakSentence = (sentence, turn) => {
            speechQueue = speechQueue.then(async () => {
              if (turn !== speakingTurn || !sentence.trim()) return;
              const response = await fetch('/tts/stream', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text: sentence})
              });
              if (!response.ok) throw new Error('Voice request failed');
              const audioBlob = await response.blob();
              if (turn !== speakingTurn) return;
              const audio = new Audio(URL.createObjectURL(audioBlob));
              currentAudio = audio;
              audio.playbackRate = 1;
              await new Promise(resolve => {
                let settled = false;
                const finish = () => {
                  if (settled) return;
                  settled = true;
                  audio.removeEventListener('ended', finish);
                  audio.removeEventListener('error', finish);
                  audio.pause();
                  const source = audio.src;
                  audio.src = '';
                  URL.revokeObjectURL(source);
                  if (currentAudio === audio) currentAudio = null;
                  if (cancelCurrentAudio === finish) cancelCurrentAudio = null;
                  resolve();
                };
                cancelCurrentAudio = finish;
                audio.addEventListener('ended', finish, {once: true});
                audio.addEventListener('error', finish, {once: true});
                audio.play().catch(finish);
                if (turn !== speakingTurn) finish();
              });
            }).catch(error => console.warn('Kiki voice could not play:', error));
          };
          const queueCompleteSentences = (nextReply, turn) => {
            const completeSentences = [...nextReply.matchAll(/[^.!?]+[.!?]+(?:[\"'”’)}\\]]*)/g)];
            for (const match of completeSentences) {
              const end = match.index + match[0].length;
              if (end > spokenChars) {
                speakSentence(match[0].slice(Math.max(0, spokenChars - match.index)), turn);
                spokenChars = end;
              }
            }
          };
          const openingReply = readReply(baselineReplyNode);
          if (openingReply.trim()) {
            activeReply = true;
            queueCompleteSentences(openingReply, speakingTurn);
          }
          new MutationObserver(() => {
            const visibleNode = currentReplyNode();
            const nextReply = readReply(visibleNode);
            if (!visibleNode || !nextReply.trim()) return;
            if (!activeReply) {
              if (visibleNode === baselineReplyNode && nextReply === previousReply) return;
              activeReply = true;
              previousReply = '';
              spokenChars = 0;
            }
            if (nextReply === previousReply) return;
            previousReply = nextReply;
            queueCompleteSentences(nextReply, speakingTurn);
          }).observe(document.body, {childList: true, subtree: true, characterData: true});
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


spotify_app = GradioApp()


@spotify_app.post("/tts/stream")
async def stream_kiki_voice(request: Request):
    """Stream one completed sentence through ElevenLabs without exposing the key."""
    if not ELEVENLABS_API_KEY:
        return HTMLResponse("Kiki’s voice is not configured.", status_code=503)
    try:
        payload = await request.json()
        text = str(payload.get("text", "")).strip()
    except (ValueError, AttributeError):
        return HTMLResponse("Invalid speech request.", status_code=400)
    if not text or len(text) > 600:
        return HTMLResponse("Speech must contain 1 to 600 characters.", status_code=400)

    client = httpx.AsyncClient(timeout=httpx.Timeout(40, connect=5))
    try:
        upstream = await client.send(
            client.build_request(
                "POST",
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream",
                headers={"xi-api-key": ELEVENLABS_API_KEY, "Accept": "audio/mpeg"},
                params={"output_format": "mp3_44100_128"},
                json={"text": text, "model_id": "eleven_multilingual_v2"},
            ),
            stream=True,
        )
        upstream.raise_for_status()
    except httpx.HTTPStatusError as exc:
        await client.aclose()
        status = 429 if exc.response.status_code == 429 else 502
        return HTMLResponse("Kiki’s voice service could not make audio.", status_code=status)
    except httpx.HTTPError:
        await client.aclose()
        return HTMLResponse("Kiki’s voice service could not be reached.", status_code=502)

    async def audio_chunks():
        try:
            async for chunk in upstream.aiter_bytes():
                if chunk:
                    yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(audio_chunks(), media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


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
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=port,
        show_error=True,
        _app=spotify_app,
    )


if __name__ == "__main__":
    main()
