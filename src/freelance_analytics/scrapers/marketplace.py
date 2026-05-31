"""Freelance-marketplace talent-search and profile/work-history scraper.

Demonstration code: the endpoints, paths and HTML selectors below are generic
placeholders (``marketplace.example.com``), not a real service.

Two modes (see ``main``):
  * ``talent-search`` — paginate search-result HTML, collecting profile IDs,
    skills and blurbs, then fetch each full profile.
  * ``profile-scrape`` — (re)fetch full profiles + work history for a saved job.

Jobs are checkpointed to JSON under ``settings.marketplace_out_dir`` so an
interrupted run resumes by ``--job-id``.

Requires a logged-in session in ``MARKETPLACE_COOKIE`` (see ``.env.example``).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
from multiprocessing import Pool

from tqdm import tqdm

from freelance_analytics.config import settings
from freelance_analytics.scrapers.http import fetch_html, fetch_json

OUT_DIR = str(settings.marketplace_out_dir)
BASE_URL = "https://marketplace.example.com"

ERROR_SEARCH_NO_PROFILES = "ERROR_SEARCH_NO_PROFILES"
ERROR_WORK_HISTORY_FETCH = "ERROR_WORK_HISTORY_FETCH"
ERROR_WORK_HISTORY_NO_TOTAL = "ERROR_WORK_HISTORY_NO_TOTAL"
ERROR_WORK_HISTORY_NO_ITEMS = "ERROR_WORK_HISTORY_NO_ITEMS"
ERROR_WORK_HISTORY_EMPTY_ITEMS = "ERROR_WORK_HISTORY_EMPTY_ITEMS"
ERROR_PROFILE_FETCH = "ERROR_PROFILE_FETCH"
ERROR_PROFILE_INVALID_RESPONSE = "ERROR_PROFILE_INVALID_RESPONSE"


def generate_job_id() -> str:
    """Generate a unique job ID from the current timestamp."""
    return hashlib.sha256(str(datetime.datetime.now()).encode()).hexdigest()


def make_job(path_template: str, **identifiers: str) -> dict[str, object]:
    os.makedirs(OUT_DIR, exist_ok=True)
    path_ = path_template.format(**identifiers)
    full = os.path.join(OUT_DIR, path_)
    if os.path.exists(full):
        try:
            with open(full, "r", encoding="utf-8") as f:
                results = json.load(f)
            if (
                set(identifiers.keys()).issubset(results.keys())
                and ("config" in results)
                and ("errors" in results)
                and ("progress" in results)
                and ("results" in results)
            ):
                return results
        except Exception:
            pass
    return {
        "job_id": generate_job_id(),
        "path": path_,
        **identifiers,
        "config": {},
        "errors": [],
        "progress": {},
        "results": [],
    }


def save_job(job: dict[str, object]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, str(job["path"])), "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)


def work_history(
    profile_uid: str,
    occupation_uid: str | None = None,
) -> dict[str, object]:
    results = make_job(
        path_template="work-history-%s-%s.json",
        profile_uid=profile_uid,
        occupation_uid=occupation_uid,
    )

    if "limit" not in results["config"]:
        results["config"]["limit"] = 20

    kinds = ["in-progress", "completed"]
    if set(kinds).issubset(set(results["progress"].keys())):
        if all(
            results["progress"][x]["found"] == results["progress"][x]["total"]
            for x in kinds
        ):
            return results
    else:
        for kind in kinds:
            url = f"{BASE_URL}/api/v3/profiles/{profile_uid}/work-history/{kind}?limit=1&page=1"
            if occupation_uid is not None:
                url += f"&specializedProfileUid={occupation_uid}"
            resp = fetch_json(url)
            if not resp or "totalItems" not in resp:
                results["errors"].append(
                    {"code": ERROR_WORK_HISTORY_NO_TOTAL, "limit": results["config"]["limit"]}
                )
                return results
            results["progress"][kind] = {"found": 0, "total": int(resp["totalItems"])}

    limit = results["config"]["limit"]
    for kind in kinds:
        page = 1
        while results["progress"][kind]["found"] < results["progress"][kind]["total"]:
            url = (
                f"{BASE_URL}/api/v3/profiles/{profile_uid}/work-history/{kind}"
                f"?limit={limit}&page={page}"
            )
            if occupation_uid is not None:
                url += f"&specializedProfileUid={occupation_uid}"
            resp = fetch_json(url)

            if not resp:
                results["errors"].append(
                    {"code": ERROR_WORK_HISTORY_FETCH, "page": page, "limit": limit}
                )
                break
            if "pageItems" not in resp:
                results["errors"].append(
                    {"code": ERROR_WORK_HISTORY_NO_ITEMS, "page": page, "limit": limit}
                )
                continue
            if "totalItems" not in resp:
                results["errors"].append(
                    {"code": ERROR_WORK_HISTORY_NO_TOTAL, "page": page, "limit": limit}
                )
                continue
            if len(resp["pageItems"]) == 0:
                results["errors"].append(
                    {"code": ERROR_WORK_HISTORY_EMPTY_ITEMS, "page": page, "limit": limit}
                )
                break

            results["results"].extend(resp["pageItems"])
            results["progress"][kind]["found"] += len(resp["pageItems"])
            results["path"] = (
                f"work-history-{profile_uid}-"
                f"{occupation_uid if occupation_uid else profile_uid}.json"
            )
            save_job(results)
            page += 1
    return results


def profile_summary(profile_ciphertext: str) -> list[dict[str, object]] | None:
    subprofiles = []
    if profile_ciphertext.startswith("~"):
        profile_ciphertext = profile_ciphertext[1:]
    for f in os.listdir(OUT_DIR):
        if f.startswith(f"profile-{profile_ciphertext}-"):
            subprofiles.append(f)

    i = 0
    while i < len(subprofiles):
        with open(os.path.join(OUT_DIR, subprofiles[i]), "r", encoding="utf-8") as f:
            try:
                body = json.load(f)
                subprofiles[i] = body
                assert "job_id" in body, "Missing job ID."
                assert "path" in body, "Missing path."
                assert "profile_ciphertext" in body, "Missing profile ciphertext."
                assert "profile_uid" in body, "Missing profile UID."
                assert "config" in body, "Missing config."
                assert "errors" in body, "Missing errors."
                assert "progress" in body, "Missing progress."
                assert "results" in body, "Missing results."
                assert len(body["results"]) == 1, "One result expected."
                assert ("profile" in body["results"][0]) or (
                    "selectedOccupation" in body["results"][0]
                ), "Missing profile or occupation."
            except Exception:
                os.remove(os.path.join(OUT_DIR, subprofiles[i]))
                subprofiles.pop(i)
                i -= 1
        i += 1

    profile_uid, profile_job = None, None
    for p in subprofiles:
        if len(p["results"]) != 0 and "profile" in p["results"][0]:
            try:
                profile_uid = p["results"][0]["profile"]["identity"]["uid"]
                profile_job = p
            except Exception:
                profile_job = None
                profile_uid = None
            break

    if not profile_uid or not profile_job or not profile_job["results"]:
        url = f"{BASE_URL}/api/v1/profiles/~{profile_ciphertext}/summary"
        profile_job = make_job(
            path_template="profile-%s-%s.json",
            profile_ciphertext=profile_ciphertext,
            profile_uid=None,
        )
        body = fetch_json(url)
        if not body:
            profile_job["errors"].append({"code": ERROR_PROFILE_FETCH})
            return profile_job
        if "profile" not in body:
            profile_job["errors"].append({"code": ERROR_PROFILE_INVALID_RESPONSE})
            return profile_job
        profile_uid = body["profile"]["identity"]["uid"]
        profile_job["results"].append(body)
        profile_job["profile_uid"] = profile_uid
        profile_job["path"] = f"profile-{profile_ciphertext}-{profile_uid}.json"
        save_job(profile_job)
        subprofiles.append(profile_job)

    assert profile_job, "Root profile summary job not found."

    specialized_profiles = [
        x["occupationInfo"]["occupationUID"]
        for x in profile_job["results"][0]["profile"]["specializedProfilesInfo"]
    ]

    results = [profile_job]
    for occupation_uid in specialized_profiles:
        subprofile_job = make_job(
            path_template=f"profile-{profile_ciphertext}-{occupation_uid}.json",
            profile_ciphertext=profile_ciphertext,
            profile_uid=occupation_uid,
        )
        if (
            (len(subprofile_job["errors"]) == 0)
            and (len(subprofile_job["results"]) == 1)
            and ("selectedOccupation" in subprofile_job["results"][0])
        ):
            continue

        url = f"{BASE_URL}/api/v1/profiles/{profile_uid}/specialized/{occupation_uid}?details"
        body = fetch_json(url)
        if not body:
            subprofile_job["errors"].append({"code": ERROR_PROFILE_FETCH})
            continue
        if "selectedOccupation" not in body:
            subprofile_job["errors"].append({"code": ERROR_PROFILE_INVALID_RESPONSE})
            continue

        subprofile_job["results"].append(body)
        results.append(subprofile_job)
        save_job(subprofile_job)

    for occupation_uid in [None, *specialized_profiles]:
        work_history(profile_uid, occupation_uid)
    return results


def talent_search(
    query: str | None = None,
    start: int = 1,
    end: int = 999,
    max_wait: int = 3,
    job_id: str | None = None,
):
    os.makedirs(OUT_DIR, exist_ok=True)
    if not job_id:
        job_id = generate_job_id()
        assert query, "Missing query."
        assert start > 0, "Invalid range."
        assert start <= end, "Invalid range."
        job = {
            "id": job_id,
            "config": {"query": query, "start": start, "end": end, "max_wait": max_wait},
            "errors": [],
            "progress": {"last_page": 0},
            "results": [],
        }
        print(f"INFO: Starting new job: {job_id}")
    else:
        path = os.path.join(OUT_DIR, f"talent-search-{job_id}.json")
        assert os.path.exists(path), "Job not found."
        with open(path, "r", encoding="utf-8") as f:
            job = json.load(f)
        print(f"INFO: Continuing job: {job_id}")

    query = job["config"]["query"]
    start = job["progress"]["last_page"] + 1
    end = job["config"]["end"]
    errors = job["errors"]

    if start == end and len(job["errors"]) == 0:
        print("INFO: Job already completed.")
        return job["results"]

    with tqdm(total=(end - start + 1 + len(errors)) * 10) as pbar:
        pbar.set_description(f'Scraping "{query}"')
        j = (start - 1) * 10
        idx = [
            x["page"] for x in errors if x["code"] == ERROR_SEARCH_NO_PROFILES
        ] + list(range(start, end + 1))
        for i in idx:
            page = fetch_html(f"{BASE_URL}/search/profiles/?q={query}&page={i}")
            profiles = (
                page.select("section.results article.profile-card") if page else None
            )
            if not profiles:
                print(f"ERROR: No profiles found on page {i}.")
                errors.append({"page": i, "code": ERROR_SEARCH_NO_PROFILES})
                continue

            for profile in profiles:
                j += 1
                pbar.update(1)
                link = profile.select_one(".title a")["href"]
                profile_ciphertext = re.match(r".*/profiles/~([a-z0-9]+).*", link).group(1)
                try:
                    skills = [
                        x.text.strip()
                        for x in profile.select_one("div.skills").select("span")
                    ]
                except Exception:
                    print(
                        f"ERROR: Failed to scrape skills on page {i} "
                        f"for profile {profile_ciphertext}"
                    )
                    errors.append({"page": i, "code": ERROR_SEARCH_NO_PROFILES})
                    continue

                blurb = profile.select_one("div.description")
                try:
                    reason = profile.select_one("button[data-test='related-jobs']")
                    related_jobs = int(
                        re.match(r".*(\d+) jobs related.*", reason.text.strip()).group(1)
                    )
                except Exception:
                    related_jobs = None

                job["results"].append(
                    {
                        "job_id": job_id,
                        "query": query,
                        "profile_ciphertext": profile_ciphertext,
                        "rank": j,
                        "skills": skills,
                        "blurb": blurb.text.strip(),
                        "related_jobs": related_jobs,
                    }
                )
                job["progress"]["last_page"] = max(
                    i, job["progress"].get("last_page", 0)
                )
                with open(
                    os.path.join(OUT_DIR, f"talent-search-{job_id}.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(job, f, indent=2)

    with Pool(4) as p:
        p.map(profile_summary, [x["profile_ciphertext"] for x in job["results"]])

    return job["results"]


def profile_scrape(job_id: str) -> None:
    with open(
        os.path.join(OUT_DIR, f"talent-search-{job_id}.json"), "r", encoding="utf-8"
    ) as f:
        data = json.load(f)
    with Pool(4) as p:
        p.map(profile_summary, [x["profile_ciphertext"] for x in data])


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape freelance-marketplace data.")
    parser.add_argument(
        "-t", "--type", required=True, choices=["talent-search", "profile-scrape"]
    )
    parser.add_argument("-q", "--query")
    parser.add_argument(
        "-r",
        "--range",
        default="1-999",
        help="Page range: [<start>]-[<end>]; at least one bound required.",
    )
    parser.add_argument("-w", "--wait", default=3, help="Max page load wait (s).")
    parser.add_argument("-j", "--job-id")
    args = parser.parse_args()

    settings.require_marketplace_session()

    if args.type == "talent-search":
        if args.job_id:
            talent_search(job_id=args.job_id)
            return
        if not args.query:
            print("ERROR: Missing query.")
            return
        assert re.match(
            r"[\d,]+\-[\d,]*|[\d,]*\-[\d.]+", args.range
        ), "Invalid range format."
        try:
            start = int(re.match(r"([\d,]+)\-[\d,]*", args.range).group(1))
        except Exception:
            start = 1
        try:
            end = int(re.match(r"[\d,]*\-([\d.]+)", args.range).group(1))
        except Exception:
            end = 999
        talent_search(args.query, start, end, args.wait)
        return

    if args.type == "profile-scrape":
        if not args.job_id:
            print("ERROR: Missing job ID.")
            return
        profile_scrape(args.job_id)


if __name__ == "__main__":
    main()
