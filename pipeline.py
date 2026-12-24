import base64
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from openai import OpenAI
from PIL import Image


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/") or "manhwa"
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", path)[-60:]


def _download_image(
    session: requests.Session,
    img_url: str,
    referer: str,
    out_path: Path,
) -> bool:
    headers = {"Referer": referer}
    for attempt in range(3):
        try:
            resp = session.get(img_url, headers=headers, timeout=30)
            if resp.status_code == 200 and resp.content:
                out_path.write_bytes(resp.content)
                with Image.open(out_path) as im:
                    im.verify()
                return True
        except Exception:
            time.sleep(1 + attempt)
    if out_path.exists():
        out_path.unlink(missing_ok=True)
    return False


def fetch_chapters(series_url: str) -> list[dict]:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )

    resp = session.get(series_url, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    containers = soup.select(
        ".reading-content img, .chapter-content img, #readerarea img, .wp-manga-chapter-img, article img"
    )
    if not containers:
        containers = soup.find_all("img")

    img_urls: list[str] = []
    seen: set[str] = set()
    for img in containers:
        raw = (
            img.get("data-src")
            or img.get("data-lazy-src")
            or img.get("data-original")
            or img.get("src")
            or ""
        ).strip()
        if not raw or raw.startswith("data:"):
            continue
        full_url = urljoin(series_url, raw)
        lower = full_url.lower()
        if any(bad in lower for bad in ("logo", "avatar", "icon", "banner", "ads", "spinner")):
            continue
        if full_url not in seen:
            seen.add(full_url)
            img_urls.append(full_url)

    if not img_urls:
        raise RuntimeError(
            "No chapter images found in static HTML (site may require JS/Browser or block requests)"
        )

    match = re.search(r"chapter[-_]?(\d+(?:\.\d+)?)", series_url, re.IGNORECASE)
    chapter_id = match.group(1) if match else "unknown"

    cache_dir = Path("output_pdfs") / "_cache" / slug_from_url(series_url) / f"ch_{chapter_id}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[Path] = []
    for idx, url in enumerate(img_urls, start=1):
        ext = os.path.splitext(urlparse(url).path)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        out_file = cache_dir / f"{idx:03d}{ext}"
        if out_file.exists() or _download_image(session, url, series_url, out_file):
            downloaded.append(out_file)

    if not downloaded:
        raise RuntimeError("Found image URLs, but downloading images failed")

    return [{"chapter": chapter_id, "images": downloaded}]


def translate_page(client: OpenAI, model: str, img_path: Path, glossary: dict) -> str:
    glossary_text = json.dumps(glossary, ensure_ascii=False)
    prompt = (
        "Translate all visible comic/manhwa text on this image into natural Burmese. "
        "Return plain text only, preserving speaker order. "
        f"Glossary/style: {glossary_text}"
    )
    ext = img_path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/webp" if ext == ".webp" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"},
                ],
            }
        ],
    )
    return (response.output_text or "").strip()


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "insufficient_quota" in msg or "no credits remaining" in msg


def build_url_to_pdf(series_url: str, out_dir: Path, chunk_size: int = 50) -> None:
    skip_translate = os.getenv("SKIP_TRANSLATE", "").strip().lower() in ("1", "true", "yes")
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    client = OpenAI(api_key=api_key) if (api_key and not skip_translate) else None

    slug = slug_from_url(series_url)
    work_dir = out_dir / slug
    work_dir.mkdir(parents=True, exist_ok=True)

    glossary_path = Path("glossary.json")
    glossary = json.loads(glossary_path.read_text(encoding="utf-8")) if glossary_path.exists() else {}

    failed: list[dict] = []
    rendered_pages: list[Image.Image] = []

    try:
        chapters = fetch_chapters(series_url)
    except Exception as exc:
        (work_dir / "failed_chapters.json").write_text(
            json.dumps(
                [{"url": series_url, "stage": "fetch", "error": str(exc)}],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return

    quota_exhausted = skip_translate or (client is None)

    for ch in chapters:
        ch_id = str(ch.get("chapter", "unknown"))
        try:
            ch_texts = []
            for img_path in ch.get("images", []):
                p = Path(img_path)
                mm_text = ""
                status = "skipped"

                if not quota_exhausted and client is not None:
                    try:
                        mm_text = translate_page(client, model, p, glossary)
                        status = "translated"
                    except Exception as exc:
                        if _is_quota_error(exc):
                            quota_exhausted = True
                            status = "skipped_no_credits"
                            failed.append(
                                {
                                    "chapter": ch_id,
                                    "page": p.name,
                                    "stage": "translate",
                                    "error": str(exc),
                                }
                            )
                        else:
                            status = "error"
                            failed.append(
                                {
                                    "chapter": ch_id,
                                    "page": p.name,
                                    "stage": "translate",
                                    "error": str(exc),
                                }
                            )

                ch_texts.append({"page": p.name, "mm": mm_text, "status": status})
                with Image.open(p) as im:
                    rendered_pages.append(im.convert("RGB"))

            (work_dir / f"ch_{ch_id}.json").write_text(
                json.dumps(ch_texts, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            failed.append({"chapter": ch_id, "stage": "render", "error": str(exc)})

    for i in range(0, len(rendered_pages), chunk_size):
        chunk = rendered_pages[i : i + chunk_size]
        if not chunk:
            continue
        pdf_path = work_dir / f"{slug}_part_{i // chunk_size + 1}.pdf"
        chunk[0].save(pdf_path, save_all=True, append_images=chunk[1:], resolution=150.0)

    for im in rendered_pages:
        im.close()

    (work_dir / "failed_chapters.json").write_text(
        json.dumps(failed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    target_url = (os.getenv("MANHWA_URL") or input("Manhwa URL: ")).strip()
    chunk_size = int(os.getenv("CHUNK_SIZE", "50"))
    build_url_to_pdf(target_url, Path("output_pdfs"), chunk_size=chunk_size)
    
