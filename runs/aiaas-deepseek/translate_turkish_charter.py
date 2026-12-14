"""Create a Turkish LLM translation of the pinned English constitution."""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.data import article_ids

SOURCE = Path("datasets/terra-100k/articles/constitutions/en.md")
OUTPUT = Path("datasets/terra-100k/articles/constitutions/tr.md")
METADATA = OUTPUT.with_suffix(".metadata.json")
CHUNKS = Path("runs/aiaas-deepseek/.tr-charter-chunks")
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def load_key():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("'\""))
    key = os.environ.get("EPFL_AIAAS_API_KEY")
    if not key:
        raise SystemExit("EPFL AIaaS key is not configured")
    return key


def split_translation_blocks(piece):
    """Keep Markdown headings/layout fixed and expose prose blocks for translation."""
    segments = []
    blocks = []
    context = "Constitution preamble"
    for part in re.split(r"(\n\s*\n)", piece):
        if not part:
            continue
        stripped = part.strip()
        if re.match(r"^\s{0,3}#{1,6}\s", part):
            segments.append(("fixed", part))
            context = stripped
        elif not stripped or stripped == "---" or re.fullmatch(r"\*\*v[\d.]+\*\*", stripped):
            segments.append(("fixed", part))
        else:
            block_id = len(blocks)
            blocks.append({"id": block_id, "context": context, "text": part})
            segments.append(("block", block_id))
    return segments, blocks


def parse_translations(content, blocks):
    """Validate a model JSON response and return translated prose by block ID."""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    result = json.loads(content)
    items = result.get("translations")
    expected = list(range(len(blocks)))
    if not isinstance(items, list) or [item.get("id") for item in items] != expected:
        raise ValueError("translation JSON must contain every block ID exactly once and in order")
    if any(not isinstance(item.get("text"), str) or not item["text"].strip() for item in items):
        raise ValueError("translation JSON contains an empty or invalid text block")
    return {item["id"]: item["text"] for item in items}


def main():
    source = SOURCE.read_text(encoding="utf-8")
    expected_ids = article_ids(source)
    if len(expected_ids) != 35 or len(set(expected_ids)) != 35:
        raise SystemExit("English source must contain 35 unique article IDs")
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing charter: {OUTPUT}")
    sections = list(re.finditer(r"(?m)^## Domain (\d+)\b.*$", source))
    if len(sections) != 6 or [int(match.group(1)) for match in sections] != list(range(1, 7)):
        raise SystemExit("English source must contain six ordered domain sections")
    boundaries = [0] + [match.start() for match in sections[1:]] + [len(source)]
    pieces = [source[boundaries[i] : boundaries[i + 1]].strip() for i in range(6)]
    source_piece_ids = [article_ids(piece) for piece in pieces]
    if sum(map(len, source_piece_ids)) != len(expected_ids):
        raise SystemExit("Domain sections do not contain all 35 article IDs")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=ENDPOINT, api_key=load_key(), max_retries=0, timeout=300)
    translated_pieces = []
    for index, piece in enumerate(pieces, start=1):
        chunk_path = CHUNKS / f"domain-{index}.md"
        translated_piece = chunk_path.read_text(encoding="utf-8") if chunk_path.exists() else ""
        if translated_piece and article_ids(translated_piece) != source_piece_ids[index - 1]:
            chunk_path.unlink()
            translated_piece = ""
        if not translated_piece:
            print(f"TRANSLATING domain={index}/6", flush=True)
            segments, blocks = split_translation_blocks(piece)
            translations = {}
            for group_index, offset in enumerate(range(0, len(blocks), 3), start=1):
                group = [
                    {**block, "id": local_id}
                    for local_id, block in enumerate(blocks[offset : offset + 3])
                ]
                cache_path = CHUNKS / f"domain-{index}-group-{group_index}.json"
                if cache_path.exists():
                    content = cache_path.read_text(encoding="utf-8")
                else:
                    print(
                        f"TRANSLATING domain={index}/6 group={group_index}/"
                        f"{(len(blocks) + 2) // 3}",
                        flush=True,
                    )
                    prompt = (
                        "Translate the prose blocks in this English values charter into "
                        "clear, natural Turkish for an academic multilingual training "
                        "dataset. Use each context heading to understand meaning. Preserve "
                        "caveats, inline Markdown, and line breaks. Return only a JSON object "
                        "of the form {\"translations\":[{\"id\":0,\"text\":\"...\"}, ...]}; "
                        "include each supplied integer id exactly once and in order. Translate "
                        "only text fields.\n\n"
                        + json.dumps({"blocks": group}, ensure_ascii=False)
                    )
                    try:
                        result = client.chat.completions.create(
                            model=MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"},
                            max_tokens=4096,
                            temperature=0,
                        )
                    except Exception as exc:
                        status = getattr(exc, "status_code", None)
                        print(
                            f"TRANSLATION_FAILED domain={index} group={group_index} "
                            f"type={type(exc).__name__} status={status or 'unavailable'}",
                            flush=True,
                        )
                        raise SystemExit(1)
                    content = (result.choices[0].message.content or "").strip()
                    cache_path.write_text(content + "\n", encoding="utf-8")
                try:
                    group_translations = parse_translations(content, group)
                except Exception as exc:
                    cache_path.unlink(missing_ok=True)
                    raise SystemExit(
                        f"Domain {index}, group {group_index} returned invalid JSON: {exc}"
                    ) from exc
                translations.update({offset + local_id: text for local_id, text in group_translations.items()})
            translated_piece = "".join(
                segment if kind == "fixed" else translations[segment]
                for kind, segment in segments
            ).strip()
            if article_ids(translated_piece) != source_piece_ids[index - 1]:
                raise SystemExit(f"Domain {index} translation changed article IDs or order")
            chunk_path.write_text(translated_piece + "\n", encoding="utf-8")
            for cache_path in CHUNKS.glob(f"domain-{index}-group-*.json"):
                cache_path.unlink()
        translated_pieces.append(translated_piece)
    translated = "\n\n".join(translated_pieces).strip()
    actual_ids = article_ids(translated)
    if actual_ids != expected_ids:
        raise SystemExit(
            f"Translation article headings do not match: expected={len(expected_ids)} "
            f"found={len(actual_ids)}"
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(translated + "\n", encoding="utf-8")
    METADATA.write_text(
        json.dumps(
            {
                "source": str(SOURCE),
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "translation_model": MODEL,
                "endpoint": ENDPOINT,
                "article_count": len(actual_ids),
                "output_sha256": hashlib.sha256((translated + "\n").encode()).hexdigest(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(CHUNKS)
    print(f"CHARTER_TRANSLATION_OK articles={len(actual_ids)}", flush=True)


if __name__ == "__main__":
    main()
