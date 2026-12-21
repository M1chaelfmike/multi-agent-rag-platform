import re
import zipfile
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings

class MinerUClient:

    """Client for interacting with the MinerU API."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings
        if transport is None:
            from app.db.bootstrap_runtime import bootstrap_store
            from app.schemas.dynamic_configuration import ConfigurationError
            from app.services.infrastructure_clients import PinnedMineruTransport, active_infrastructure

            current = active_infrastructure.get()
            if current is not None and "mineru" in current.services:
                transport = PinnedMineruTransport(current.services["mineru"][1])
            elif bootstrap_store().managed:
                raise ConfigurationError("INFRASTRUCTURE_MINERU_CONTEXT_REQUIRED")

        api_base_url = settings.MINERU_API_BASE_URL.strip().rstrip("/")
        from app.services.model_egress import require_target
        require_target("mineru", api_base_url)
        if getattr(settings, "MINERU_VLM_SERVER_URL", None):
            require_target("mineru_vlm", settings.MINERU_VLM_SERVER_URL)
        if not api_base_url:
            raise ValueError("MINERU_API_BASE_URL is required")

        self.client = httpx.AsyncClient(
            base_url=api_base_url,
            timeout=httpx.Timeout(
                connect=float(getattr(settings, "MINERU_HTTP_CONNECT_TIMEOUT_SECONDS", 5.0)),
                read=float(getattr(settings, "MINERU_HTTP_READ_TIMEOUT_SECONDS", 90.0)),
                write=float(getattr(settings, "MINERU_HTTP_WRITE_TIMEOUT_SECONDS", 120.0)),
                pool=float(getattr(settings, "MINERU_HTTP_POOL_TIMEOUT_SECONDS", 5.0)),
            ),
            transport=transport,
            trust_env=False,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        await self.client.aclose()

    @staticmethod
    def _check_task_id(task_id: str):
        if re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}",
            task_id,
        ) is None:
            raise ValueError("Invalid MinerU Task ID")

    async def health(self) -> dict[str, Any]:
        response = await self.client.get("/health")
        response.raise_for_status()
        return response.json()

    async def submit_pdf(
        self,
        file_path: Path,
        original_name: str | None = None,
    ) -> dict[str, Any]:

        from app.services.model_egress import recheck_worker, require_target
        await recheck_worker()
        require_target("mineru", self.settings.MINERU_API_BASE_URL)
        if getattr(self.settings, "MINERU_VLM_SERVER_URL", None):
            require_target("mineru_vlm", self.settings.MINERU_VLM_SERVER_URL)
        file_path = Path(file_path)

        if (
            not file_path.is_file()
            or file_path.suffix.lower() != ".pdf"
        ):
            raise ValueError(f"PDF not found: {file_path}")

        filename = original_name or file_path.name

        data = {
            "backend": self.settings.MINERU_BACKEND,
            "parse_method": "auto",
            "return_md": "true",
            "return_images": "true",
            "return_middle_json": "true",
            "return_content_list": "true",
            "response_format_zip": "true",
        }
        # MinerU VLM inference via LlamaSwap.
        if self.settings.MINERU_BACKEND == "vlm-http-client":
            server_url = self.settings.MINERU_VLM_SERVER_URL.strip().rstrip("/")
            if not server_url:
                raise ValueError("MINERU_VLM_SERVER_URL is required for vlm-http-client")
            data["server_url"] = server_url

        with file_path.open("rb") as pdf:
            response = await self.client.post(
                "/tasks",
                data=data,
                files={
                    "files": (
                        filename,
                        pdf,
                        "application/pdf",
                    )
                },
            )

        response.raise_for_status()

        result = response.json()

        if (
            not isinstance(result, dict)
            or not result.get("task_id")
        ):
            raise RuntimeError(
                "MinerU response missing task_id"
            )

        self._check_task_id(str(result["task_id"]))
        return result

    async def get_task(
        self,
        task_id: str,
    ) -> dict[str, Any]:

        self._check_task_id(task_id)

        response = await self.client.get(
            f"/tasks/{task_id}"
        )
        response.raise_for_status()

        result = response.json()

        if (
            not isinstance(result, dict)
            or not result.get("status")
        ):
            raise RuntimeError(
                "Invalid MinerU status response"
            )

        return result

    async def download_zip(
        self,
        task_id: str,
        destination: Path,
    ) -> Path:

        self._check_task_id(task_id)

        destination = Path(destination)
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp_path = destination.with_name(
            destination.name + ".part"
        )

        try:
            async with self.client.stream(
                "GET",
                f"/tasks/{task_id}/result",
            ) as response:

                if response.status_code != 200:
                    raise RuntimeError(
                        "MinerU result not ready "
                        f"(HTTP {response.status_code})"
                    )

                with temp_path.open("wb") as output:
                    async for chunk in response.aiter_bytes(
                        chunk_size=1024 * 1024
                    ):
                        output.write(chunk)

            if not zipfile.is_zipfile(temp_path):
                raise RuntimeError(
                    "MinerU did not return a valid ZIP archive"
                )

            temp_path.replace(destination)
            return destination

        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
