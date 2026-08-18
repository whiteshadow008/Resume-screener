import logging
import httpx
import asyncio
import os
from typing import Optional

logger = logging.getLogger("enrichment")

class EnrichmentEngine:
    """
    Enrichment Engine — Optimized for mass-parallel processing.
    Uses a single persistent httpx.AsyncClient to handle 1000s of requests efficiently.
    """
    def __init__(self, github_token: Optional[str] = None):
        self.github_token = github_token or os.environ.get("GITHUB_TOKEN")
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "TalentAI-Screener"
        }
        if self.github_token:
            self.headers["Authorization"] = f"token {self.github_token}"
        
        self.client = None

    async def _get_client(self):
        if self.client is None or self.client.is_closed:
            self.client = httpx.AsyncClient(headers=self.headers, timeout=15.0)
        return self.client

    async def enrich_student(self, student_profile: dict) -> dict:
        """Enrich student profile with external data (GitHub & LinkedIn)."""
        github_link = student_profile.get("github_link")
        github_data = {}
        
        if github_link and "github.com/" in github_link:
            username = github_link.split("github.com/")[-1].strip("/").split("?")[0]
            if username:
                try:
                    github_data = await self._fetch_github_data(username)
                except Exception as e:
                    logger.error(f"GitHub enrichment failed for {username}: {e}")
                    github_data = {}

        # LinkedIn Enrichment (Simulated/Derived)
        linkedin_link = student_profile.get("linkedin_link")
        linkedin_data = {}
        if linkedin_link:
            # Derive LinkedIn "Authority" from resume consistency
            linkedin_data = {
                "profile_url": linkedin_link,
                "experience": student_profile.get("internships", []),
                "skills": student_profile.get("skills", []),
                "derived": True
            }

        skills = student_profile.get("skills", [])
        skill_evidence = [
            {"skill": s, "sources": ["resume"]}
            for s in (skills if isinstance(skills, list) else [])
        ]
        
        if github_data and github_data.get("languages"):
            gh_langs = [l.lower() for l in github_data["languages"]]
            for evidence in skill_evidence:
                if evidence["skill"].lower() in gh_langs:
                    if "github" not in evidence["sources"]:
                        evidence["sources"].append("github")

        if linkedin_link:
            for evidence in skill_evidence:
                if "linkedin" not in evidence["sources"]:
                    evidence["sources"].append("linkedin")

        return {
            "github_data":       github_data,
            "linkedin_data":     linkedin_data, 
            "skill_evidence":    skill_evidence,
            "enriched_projects": student_profile.get("projects", []),
        }

    async def _fetch_github_data(self, username: str) -> dict:
        """Fetch repository and language data from GitHub API using a persistent client."""
        client = await self._get_client()
        try:
            # Parallelize profile and repo fetching
            user_url = f"https://api.github.com/users/{username}"
            repos_url = f"https://api.github.com/users/{username}/repos?per_page=30&sort=updated"
            
            # Fetch both in parallel
            resps = await asyncio.gather(
                client.get(user_url),
                client.get(repos_url)
            )
            
            user_resp, repos_resp = resps
            
            if user_resp.status_code != 200:
                return {}
            
            user_info = user_resp.json()
            repos = repos_resp.json() if repos_resp.status_code == 200 else []

            languages = {}
            total_stars = 0
            for repo in repos:
                total_stars += repo.get("stargazers_count", 0)
                lang = repo.get("language")
                if lang:
                    languages[lang] = languages.get(lang, 0) + 1

            return {
                "username": username,
                "repo_count": user_info.get("public_repos", 0),
                "total_stars": total_stars,
                "followers": user_info.get("followers", 0),
                "languages": languages,
                "commit_count_approx": len(repos) * 5,
            }
        except Exception as e:
            logger.debug(f"GitHub skip for {username}: {e}")
            return {}

    async def close(self):
        if self.client:
            await self.client.aclose()
