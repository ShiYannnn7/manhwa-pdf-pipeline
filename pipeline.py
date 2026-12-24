import base64
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from openai import OpenAI
from PIL import Image


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/") or "manhwa"
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", path)[-60:]


def fetch_chapters(series_url: str) -> list[dict]:
    # Target site chapter/image scraper goes here.
    # Return format: [{"chapter": "1", "images": [Path("..."), ...]}]
    raise NotImplementedError("Implement chapter/image fetcher for the target site")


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


def build_url_to_pdf(series_url: str, out_dir: Path, chunk_size: int = 50) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY environment variable")

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    client = OpenAI(api_key=api_key)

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
            json.dumps([{"url": series_url, "stage": "fetch", "error": str(exc)}], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    for ch in chapters:
        ch_id = str(ch.get("chapter", "unknown"))
        try:
            ch_texts = []
            for img_path in ch.get("images", []):
                p = Path(img_path)
                mm_text = translate_page(client, model, p, glossary)
                ch_texts.append({"page": p.name, "mm": mm_text})
                with Image.open(p) as im:
                    rendered_pages.append(im.convert("RGB"))

            (work_dir / f"ch_{ch_id}.json").write_text(
                json.dumps(ch_texts, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            failed.append({"chapter": ch_id, "stage": "translate", "error": str(exc)})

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
    
