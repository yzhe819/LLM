"""Zero-dependency atomic HTTP(S) file downloader with macOS SSL CA fallback."""

from __future__ import annotations

import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, BinaryIO, Mapping, Optional

from constants import (
    ALLOWED_URL_SCHEMES,
    BYTES_PER_MB,
    DARWIN_SYSTEM_CA_BUNDLE,
    DOWNLOAD_CHUNK_BYTES,
    HTTP_OPTIONAL_MISSING_CODES,
    HTTP_TIMEOUT_SEC,
    HTTP_USER_AGENT,
    PERCENT_SCALE,
    TEMP_DOWNLOAD_SUFFIX,
)


def validate_http_url(url: str) -> None:
    """Reject non-HTTP(S) schemes or hostless URLs before opening or following redirects."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise ValueError(f"Unsupported or unsafe URL (only http/https allowed): '{url}'")


def _parse_content_length(headers: Mapping[str, str]) -> int:
    raw_length = headers.get("Content-Length")
    if raw_length and raw_length.isdigit():
        return int(raw_length)
    return 0


def _has_usable_default_verify_paths() -> bool:
    verify_paths = ssl.get_default_verify_paths()
    has_cafile = bool(verify_paths.cafile and os.path.isfile(verify_paths.cafile))
    has_capath = bool(verify_paths.capath and os.path.isdir(verify_paths.capath))
    return has_cafile or has_capath


def _build_darwin_ca_ssl_context() -> Optional[ssl.SSLContext]:
    """Return a verified SSLContext backed by /etc/ssl/cert.pem on macOS if available."""
    if sys.platform != "darwin" or not os.path.isfile(DARWIN_SYSTEM_CA_BUNDLE):
        return None
    return ssl.create_default_context(cafile=DARWIN_SYSTEM_CA_BUNDLE)


def _is_ssl_verification_failure(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, ssl.SSLCertVerificationError
    ):
        return True
    return False


def _open_url_with_verified_tls(request: urllib.request.Request, url: str) -> Any:
    """Open an HTTP(S) request, using macOS /etc/ssl/cert.pem when Python lacks a CA bundle."""
    is_https = urllib.parse.urlparse(url).scheme == "https"
    initial_context: Optional[ssl.SSLContext] = None
    if is_https and sys.platform == "darwin" and not _has_usable_default_verify_paths():
        initial_context = _build_darwin_ca_ssl_context()

    try:
        if initial_context is not None:
            return urllib.request.urlopen(
                request, timeout=HTTP_TIMEOUT_SEC, context=initial_context
            )
        return urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SEC)
    except (urllib.error.URLError, ssl.SSLCertVerificationError) as err:
        if is_https and initial_context is None and _is_ssl_verification_failure(err):
            fallback_context = _build_darwin_ca_ssl_context()
            if fallback_context is not None:
                return urllib.request.urlopen(
                    request, timeout=HTTP_TIMEOUT_SEC, context=fallback_context
                )
        raise


def _stream_response_with_progress(
    response: BinaryIO,
    temp_path: str,
    dest_path: str,
    total_bytes: int,
) -> int:
    """Stream response chunks to temp_path, adapting progress output to TTY vs redirected logs."""
    is_interactive_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    downloaded_bytes = 0

    with open(temp_path, "wb") as dest_file:
        while True:
            chunk = response.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            dest_file.write(chunk)
            downloaded_bytes += len(chunk)

            if is_interactive_tty and total_bytes > 0:
                done_mb = downloaded_bytes / BYTES_PER_MB
                total_mb = total_bytes / BYTES_PER_MB
                percent_done = PERCENT_SCALE * downloaded_bytes / total_bytes
                sys.stdout.write(
                    f"\r        {done_mb:7.2f} / {total_mb:7.2f} MB ({percent_done:5.1f}%)"
                )
                sys.stdout.flush()

    if is_interactive_tty and total_bytes > 0:
        sys.stdout.write("\n")
        sys.stdout.flush()
    elif not is_interactive_tty:
        done_mb = downloaded_bytes / BYTES_PER_MB
        print(f"[DONE]  Downloaded {done_mb:.2f} MB -> {dest_path}")

    return downloaded_bytes


def download_file(
    url: str,
    dest_path: str,
    token: Optional[str] = None,
    optional: bool = False,
) -> bool:
    """Download an http(s) URL atomically to dest_path, reusing any non-empty cached copy."""
    validate_http_url(url)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[CACHE] Using existing {dest_path}")
        return True

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    headers = {"User-Agent": HTTP_USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers)
    temp_path = dest_path + TEMP_DOWNLOAD_SUFFIX
    try:
        with _open_url_with_verified_tls(request, url) as response:
            if hasattr(response, "geturl"):
                validate_http_url(response.geturl())

            total_bytes = _parse_content_length(response.headers)
            print(f"[DOWN]  {url}")
            _stream_response_with_progress(response, temp_path, dest_path, total_bytes)
            os.replace(temp_path, dest_path)
            return True

    except urllib.error.HTTPError as http_error:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if optional and http_error.code in HTTP_OPTIONAL_MISSING_CODES:
            return False
        raise RuntimeError(
            f"HTTP {http_error.code} downloading {url}: {http_error.reason}"
        ) from http_error

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
