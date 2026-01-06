#!/usr/bin/env python3
"""
Script to find potential metadata issues in DANDI Hub related to paper links.

This script:
1. Fetches dandisets from the DANDI API
2. Checks for linked papers with dcite:IsDescribedBy relation (excluding Zenodo)
3. For dandisets without linked papers, uses Claude Sonnet 4.5 to find potential papers from the summary
4. Outputs results to a CSV file

Features:
- Caching of DANDI API and Claude responses to avoid redundant calls
- Parallel fetching for improved performance
"""

import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import anthropic
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(".env")
if env_path.exists():
    load_dotenv(env_path)
else:
    # Also try the script's directory
    script_dir = Path(__file__).parent
    env_path = script_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path)


DANDI_API_BASE = "https://api.dandiarchive.org/api"
OUTPUT_CSV = "dandi_paper_metadata_issues.csv"
CACHE_DIR = Path(".dandi_cache")

# Global flag to skip Claude API calls (set via command line)
SKIP_CLAUDE = False

# Parallelization settings
DANDI_WORKERS = 10  # Number of parallel workers for DANDI API
CLAUDE_WORKERS = 5  # Number of parallel workers for Claude API


def get_cache_path(cache_type: str, key: str) -> Path:
    """Get the cache file path for a given type and key."""
    cache_subdir = CACHE_DIR / cache_type
    cache_subdir.mkdir(parents=True, exist_ok=True)
    # Use hash for long keys
    safe_key = hashlib.md5(key.encode()).hexdigest() if len(key) > 100 else key
    return cache_subdir / f"{safe_key}.json"


def load_from_cache(cache_type: str, key: str) -> Optional[dict]:
    """Load data from cache if it exists."""
    cache_path = get_cache_path(cache_type, key)
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_to_cache(cache_type: str, key: str, data: dict) -> None:
    """Save data to cache."""
    cache_path = get_cache_path(cache_type, key)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_all_dandiset_ids() -> list[str]:
    """Fetch all dandiset IDs from the DANDI API."""
    # Check cache first
    cached = load_from_cache("dandiset_ids", "all_ids")
    if cached:
        print(f"Loaded {len(cached['ids'])} dandiset IDs from cache")
        return cached["ids"]

    dandiset_ids = []
    url = f"{DANDI_API_BASE}/dandisets/?page_size=100"

    while url:
        print(f"Fetching dandisets from: {url}")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()

        for dandiset in data.get("results", []):
            dandiset_ids.append(dandiset["identifier"])

        url = data.get("next")
        time.sleep(0.1)  # Be nice to the API

    print(f"Found {len(dandiset_ids)} dandisets")

    # Cache the results
    save_to_cache("dandiset_ids", "all_ids", {"ids": dandiset_ids})

    return dandiset_ids


def get_dandiset_metadata(dandiset_id: str) -> Optional[dict]:
    """Fetch metadata for a specific dandiset version.

    Tries published version first, falls back to draft.
    """
    # Check cache first
    cached = load_from_cache("metadata", dandiset_id)
    if cached:
        return cached

    # Try to get the most recent published version first
    try:
        url = f"{DANDI_API_BASE}/dandisets/{dandiset_id}/"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        dandiset_info = response.json()

        # Check if there's a published version
        if dandiset_info.get("most_recent_published_version"):
            version = dandiset_info["most_recent_published_version"]["version"]
            version_url = (
                f"{DANDI_API_BASE}/dandisets/{dandiset_id}/versions/{version}/"
            )
        else:
            # Fall back to draft
            version_url = f"{DANDI_API_BASE}/dandisets/{dandiset_id}/versions/draft/"

        response = requests.get(version_url, timeout=30)
        response.raise_for_status()
        metadata = response.json()

        # Cache the result
        save_to_cache("metadata", dandiset_id, metadata)

        return metadata

    except requests.RequestException as e:
        print(f"Error fetching metadata for {dandiset_id}: {e}")
        return None


def find_linked_papers(metadata: dict) -> list[dict]:
    """Find papers linked with dcite:IsDescribedBy that are NOT from Zenodo."""
    papers = []

    related_resources = metadata.get("relatedResource", [])
    if not related_resources:
        return papers

    for resource in related_resources:
        relation = resource.get("relation", "")
        url = resource.get("url", "")
        identifier = resource.get("identifier", "")

        # Check if it's an IsDescribedBy relation
        if "IsDescribedBy" in relation:
            # Exclude Zenodo links
            if "zenodo" not in url.lower() and "zenodo" not in identifier.lower():
                papers.append(
                    {
                        "title": resource.get("name", ""),
                        "url": url,
                        "identifier": identifier,
                        "relation": relation,
                    }
                )

    return papers


def extract_summary(metadata: dict) -> str:
    """Extract the summary/description from dandiset metadata."""
    description = metadata.get("description", "")
    name = metadata.get("name", "")

    # Also include any keywords or other relevant info
    keywords = metadata.get("keywords", [])
    keywords_str = ", ".join(keywords) if keywords else ""

    summary = f"Title: {name}\n\nDescription: {description}"
    if keywords_str:
        summary += f"\n\nKeywords: {keywords_str}"

    return summary


def find_paper_with_claude(summary: str, dandiset_id: str) -> dict:
    """Use Claude Sonnet 4.5 to find potential papers from the summary."""
    global SKIP_CLAUDE

    if SKIP_CLAUDE:
        return {"citation": "SKIPPED_CLAUDE", "link": ""}

    # Check cache first (use hash of summary as key)
    cache_key = f"{dandiset_id}_{hashlib.md5(summary.encode()).hexdigest()[:16]}"
    cached = load_from_cache("claude", cache_key)
    if cached:
        return cached

    client = anthropic.Anthropic()

    prompt = f"""Based on the following dataset summary from the DANDI neuroscience archive (Dandiset ID: {dandiset_id}), identify if there appears to be a related scientific paper that describes this data.

Dataset Summary:
{summary}

If you can identify a potential paper that this dataset is likely associated with:
1. Provide the citation in a standard format (Author et al., Year, Title, Journal)
2. Provide a link to the paper (DOI link preferred, or journal link)

If you cannot identify a specific paper, respond with "NO_PAPER_FOUND".

Important: Only suggest a paper if you have strong evidence from the summary text (e.g., explicit mention of a paper, author names that suggest a publication, or very specific methodological descriptions that match known papers). Do not guess.

Respond in JSON format:
{{"citation": "Author et al., Year. Title. Journal.", "link": "https://doi.org/..."}}
or
{{"citation": "NO_PAPER_FOUND", "link": ""}}
"""

    try:
        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )

        response_text = message.content[0].text.strip()

        # Try to parse JSON from the response
        # Handle cases where Claude might wrap in markdown code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()

        result = json.loads(response_text)

        # Cache the result
        save_to_cache("claude", cache_key, result)

        return result

    except (anthropic.APIError, json.JSONDecodeError, IndexError) as e:
        print(f"Error calling Claude for {dandiset_id}: {e}")
        return {"citation": "ERROR", "link": ""}


def process_dandiset(dandiset_id: str, verbose: bool = True) -> dict:
    """Process a single dandiset and return results."""
    if verbose:
        print(f"Processing dandiset {dandiset_id}...")

    result = {
        "dandiset_id": dandiset_id,
        "has_linked_paper": False,
        "potential_linked_paper_citation": "",
        "potential_linked_paper_link": "",
    }

    metadata = get_dandiset_metadata(dandiset_id)
    if not metadata:
        result["potential_linked_paper_citation"] = "ERROR_FETCHING_METADATA"
        return result

    # Check for existing linked papers (IsDescribedBy, non-Zenodo)
    linked_papers = find_linked_papers(metadata)

    if linked_papers:
        result["has_linked_paper"] = True
        # Use the first linked paper
        paper = linked_papers[0]
        result["potential_linked_paper_citation"] = paper.get("title", "")
        result["potential_linked_paper_link"] = paper.get("url", "")
    else:
        # No linked paper found - use Claude to find potential papers
        summary = extract_summary(metadata)

        if summary and len(summary) > 50:  # Only if there's meaningful content
            claude_result = find_paper_with_claude(summary, dandiset_id)

            if (
                claude_result.get("citation")
                and claude_result["citation"] != "NO_PAPER_FOUND"
            ):
                result["potential_linked_paper_citation"] = claude_result.get(
                    "citation", ""
                )
                result["potential_linked_paper_link"] = claude_result.get("link", "")

    return result


def fetch_all_metadata_parallel(dandiset_ids: list[str]) -> dict[str, Optional[dict]]:
    """Fetch metadata for all dandisets in parallel."""
    print(f"Fetching metadata for {len(dandiset_ids)} dandisets in parallel...")
    metadata_map = {}

    with ThreadPoolExecutor(max_workers=DANDI_WORKERS) as executor:
        future_to_id = {
            executor.submit(get_dandiset_metadata, did): did for did in dandiset_ids
        }

        completed = 0
        for future in as_completed(future_to_id):
            did = future_to_id[future]
            try:
                metadata_map[did] = future.result()
            except Exception as e:
                print(f"Error fetching {did}: {e}")
                metadata_map[did] = None

            completed += 1
            if completed % 50 == 0:
                print(f"  Fetched metadata for {completed}/{len(dandiset_ids)} dandisets")

    print(f"Completed fetching metadata for {len(metadata_map)} dandisets")
    return metadata_map


def process_dandisets_needing_claude(
    dandisets_needing_claude: list[tuple[str, str]]
) -> dict[str, dict]:
    """Process dandisets that need Claude API calls in parallel."""
    if not dandisets_needing_claude:
        return {}

    print(
        f"Processing {len(dandisets_needing_claude)} dandisets with Claude API in parallel..."
    )
    claude_results = {}

    with ThreadPoolExecutor(max_workers=CLAUDE_WORKERS) as executor:
        future_to_id = {
            executor.submit(find_paper_with_claude, summary, did): did
            for did, summary in dandisets_needing_claude
        }

        completed = 0
        for future in as_completed(future_to_id):
            did = future_to_id[future]
            try:
                claude_results[did] = future.result()
            except Exception as e:
                print(f"Error processing {did} with Claude: {e}")
                claude_results[did] = {"citation": "ERROR", "link": ""}

            completed += 1
            if completed % 20 == 0:
                print(
                    f"  Processed {completed}/{len(dandisets_needing_claude)} with Claude"
                )

    print(f"Completed Claude processing for {len(claude_results)} dandisets")
    return claude_results


def main():
    """Main function to process all dandisets and write results."""
    print("Starting DANDI paper metadata analysis...")
    print("=" * 60)

    # Check for API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Warning: ANTHROPIC_API_KEY not set. Claude API calls will fail.")
        print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")

    # Get all dandiset IDs
    dandiset_ids = get_all_dandiset_ids()

    # Phase 1: Fetch all metadata in parallel
    print("\n--- Phase 1: Fetching DANDI metadata ---")
    metadata_map = fetch_all_metadata_parallel(dandiset_ids)

    # Phase 2: Process metadata and identify dandisets needing Claude
    print("\n--- Phase 2: Processing metadata ---")
    results = []
    dandisets_needing_claude = []  # List of (dandiset_id, summary) tuples

    for dandiset_id in dandiset_ids:
        result = {
            "dandiset_id": dandiset_id,
            "has_linked_paper": False,
            "potential_linked_paper_citation": "",
            "potential_linked_paper_link": "",
            "dandiset_metadata": "",
        }

        metadata = metadata_map.get(dandiset_id)
        if not metadata:
            result["potential_linked_paper_citation"] = "ERROR_FETCHING_METADATA"
            results.append(result)
            continue

        # Store the full metadata as JSON string
        result["dandiset_metadata"] = json.dumps(metadata, ensure_ascii=False)

        # Check for existing linked papers (IsDescribedBy, non-Zenodo)
        linked_papers = find_linked_papers(metadata)

        if linked_papers:
            result["has_linked_paper"] = True
            paper = linked_papers[0]
            result["potential_linked_paper_citation"] = paper.get("title", "")
            result["potential_linked_paper_link"] = paper.get("url", "")
            results.append(result)
        else:
            # No linked paper - need Claude
            summary = extract_summary(metadata)
            if summary and len(summary) > 50:
                dandisets_needing_claude.append((dandiset_id, summary))
            results.append(result)  # Will be updated after Claude processing

    print(f"Found {len(dandisets_needing_claude)} dandisets needing Claude analysis")

    # Phase 3: Process with Claude in parallel
    if dandisets_needing_claude and not SKIP_CLAUDE:
        print("\n--- Phase 3: Claude API analysis ---")
        claude_results = process_dandisets_needing_claude(dandisets_needing_claude)

        # Update results with Claude responses
        for result in results:
            did = result["dandiset_id"]
            if did in claude_results:
                claude_result = claude_results[did]
                if (
                    claude_result.get("citation")
                    and claude_result["citation"] != "NO_PAPER_FOUND"
                ):
                    result["potential_linked_paper_citation"] = claude_result.get(
                        "citation", ""
                    )
                    result["potential_linked_paper_link"] = claude_result.get("link", "")

    # Write final results
    write_results(results)
    print(f"\n{'=' * 60}")
    print(f"Analysis complete! Results saved to {OUTPUT_CSV}")

    # Summary statistics
    total = len(results)
    with_linked = sum(1 for r in results if r["has_linked_paper"])
    with_potential = sum(
        1
        for r in results
        if r["potential_linked_paper_citation"]
        and r["potential_linked_paper_citation"]
        not in ["", "ERROR", "ERROR_FETCHING_METADATA", "NO_PAPER_FOUND", "SKIPPED_CLAUDE"]
    )

    print(f"\nSummary:")
    print(f"  Total dandisets: {total}")
    print(f"  With linked papers (IsDescribedBy, non-Zenodo): {with_linked}")
    print(
        f"  Without linked papers but potential found by Claude: {with_potential - with_linked}"
    )
    print(f"  No paper information: {total - with_potential}")


def write_results(results: list[dict]):
    """Write results to CSV file."""
    fieldnames = [
        "dandiset_id",
        "has_linked_paper",
        "potential_linked_paper_citation",
        "potential_linked_paper_link",
        "dandiset_metadata",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def test_run(num_dandisets: int = 5):
    """Test run with a small number of dandisets."""
    print(f"Test run with {num_dandisets} dandisets...")
    print("=" * 60)

    # Get all dandiset IDs but only process a few
    dandiset_ids = get_all_dandiset_ids()[:num_dandisets]

    # Use parallel processing even for test
    print("\n--- Fetching metadata in parallel ---")
    metadata_map = fetch_all_metadata_parallel(dandiset_ids)

    results = []
    dandisets_needing_claude = []

    for dandiset_id in dandiset_ids:
        result = {
            "dandiset_id": dandiset_id,
            "has_linked_paper": False,
            "potential_linked_paper_citation": "",
            "potential_linked_paper_link": "",
            "dandiset_metadata": "",
        }

        metadata = metadata_map.get(dandiset_id)
        if not metadata:
            result["potential_linked_paper_citation"] = "ERROR_FETCHING_METADATA"
            results.append(result)
            continue

        # Store the full metadata as JSON string
        result["dandiset_metadata"] = json.dumps(metadata, ensure_ascii=False)

        linked_papers = find_linked_papers(metadata)

        if linked_papers:
            result["has_linked_paper"] = True
            paper = linked_papers[0]
            result["potential_linked_paper_citation"] = paper.get("title", "")
            result["potential_linked_paper_link"] = paper.get("url", "")
        else:
            summary = extract_summary(metadata)
            if summary and len(summary) > 50:
                dandisets_needing_claude.append((dandiset_id, summary))

        results.append(result)

    # Process with Claude
    if dandisets_needing_claude and not SKIP_CLAUDE:
        print("\n--- Processing with Claude ---")
        claude_results = process_dandisets_needing_claude(dandisets_needing_claude)

        for result in results:
            did = result["dandiset_id"]
            if did in claude_results:
                claude_result = claude_results[did]
                if (
                    claude_result.get("citation")
                    and claude_result["citation"] != "NO_PAPER_FOUND"
                ):
                    result["potential_linked_paper_citation"] = claude_result.get(
                        "citation", ""
                    )
                    result["potential_linked_paper_link"] = claude_result.get("link", "")

    # Print results
    print("\n--- Results ---")
    for result in results:
        print(f"\n{result['dandiset_id']}:")
        print(f"  has_linked_paper: {result['has_linked_paper']}")
        if result["potential_linked_paper_citation"]:
            citation = result["potential_linked_paper_citation"]
            print(
                f"  citation: {citation[:80]}..."
                if len(citation) > 80
                else f"  citation: {citation}"
            )

    write_results(results)
    print(f"\n{'=' * 60}")
    print(f"Test complete! Results saved to {OUTPUT_CSV}")


def clear_cache():
    """Clear all cached data."""
    import shutil

    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
        print(f"Cache cleared: {CACHE_DIR}")
    else:
        print("No cache to clear")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Find potential metadata issues in DANDI Hub related to paper links."
    )
    parser.add_argument(
        "--test",
        type=int,
        nargs="?",
        const=5,
        metavar="N",
        help="Run in test mode with N dandisets (default: 5)",
    )
    parser.add_argument(
        "--skip-claude",
        action="store_true",
        help="Skip Claude API calls (useful for testing DANDI API integration)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_CSV,
        help=f"Output CSV file path (default: {OUTPUT_CSV})",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear all cached data before running",
    )
    parser.add_argument(
        "--dandi-workers",
        type=int,
        default=DANDI_WORKERS,
        help=f"Number of parallel workers for DANDI API (default: {DANDI_WORKERS})",
    )
    parser.add_argument(
        "--claude-workers",
        type=int,
        default=CLAUDE_WORKERS,
        help=f"Number of parallel workers for Claude API (default: {CLAUDE_WORKERS})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Set global flags
    if args.skip_claude:
        SKIP_CLAUDE = True
        print("Note: Skipping Claude API calls")

    if args.output != OUTPUT_CSV:
        OUTPUT_CSV = args.output

    if args.dandi_workers != DANDI_WORKERS:
        DANDI_WORKERS = args.dandi_workers

    if args.claude_workers != CLAUDE_WORKERS:
        CLAUDE_WORKERS = args.claude_workers

    if args.clear_cache:
        clear_cache()

    if args.test is not None:
        test_run(args.test)
    else:
        main()
