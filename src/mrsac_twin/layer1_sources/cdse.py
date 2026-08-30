"""Copernicus Data Space Ecosystem (CDSE) client -- Report Section 4, Layer 1.

Two distinct capabilities, with very different credential requirements:

* **Search** (``search_products``) -- the OData catalogue is PUBLIC. No account
  is needed to discover what imagery exists. Verified working.
* **Download** (``download_product``) -- requires a free CDSE account. Set
  ``CDSE_USERNAME`` / ``CDSE_PASSWORD`` in ``.env``. Register at
  https://dataspace.copernicus.eu/ (see README, "Credentials").

If credentials are absent the download call raises :class:`MissingCredentials`
with an actionable message rather than failing obscurely; callers are expected
to catch it and fall back to the cached/synthetic sample so the rest of the
pipeline is never blocked.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests
from tqdm import tqdm

from ..common.config import BBox, Config, load_config
from ..common.logging_utils import get_logger

log = get_logger("layer1.cdse")

TIMEOUT = 120


class MissingCredentials(RuntimeError):
    """Raised when a download is attempted without CDSE credentials."""


@dataclass
class Product:
    """One catalogue entry."""

    id: str
    name: str
    start: str
    size_bytes: int
    online: bool
    footprint: str | None = None

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    @property
    def date(self) -> str:
        return self.start[:10]

    @property
    def platform(self) -> str:
        return self.name[:3]  # e.g. S1A, S2B

    def __str__(self) -> str:
        state = "online" if self.online else "ARCHIVED(needs staging)"
        return f"{self.date} {self.size_gb:5.2f}GB {state:>22} {self.name}"


# ---------------------------------------------------------------------------
# Search -- no credentials required
# ---------------------------------------------------------------------------
def search_products(
    bbox: BBox,
    start_date: str,
    end_date: str,
    collection: str = "SENTINEL-1",
    product_type: str | None = "GRD",
    max_cloud_cover: float | None = None,
    limit: int = 50,
    cfg: Config | None = None,
) -> list[Product]:
    """Query the public CDSE OData catalogue.

    ``start_date`` / ``end_date`` are ``YYYY-MM-DD``.
    """
    cfg = cfg or load_config()
    url = cfg["sources"]["copernicus"]["catalogue_url"]

    intersects = "OData.CSC.Intersects(area=geography'SRID=4326;{}')".format(
        bbox.as_wkt_polygon()
    )
    clauses = [
        "Collection/Name eq '{}'".format(collection),
        intersects,
        "ContentDate/Start gt {}T00:00:00.000Z".format(start_date),
        "ContentDate/Start lt {}T23:59:59.999Z".format(end_date),
    ]
    if product_type:
        clauses.append(
            "Attributes/OData.CSC.StringAttribute/any("
            "a:a/Name eq 'productType' and a/Value eq '{}')".format(product_type)
        )
    if max_cloud_cover is not None:
        clauses.append(
            "Attributes/OData.CSC.DoubleAttribute/any("
            "a:a/Name eq 'cloudCover' and a/Value le {})".format(max_cloud_cover)
        )

    params = {
        "$filter": " and ".join(clauses),
        "$top": str(limit),
        "$orderby": "ContentDate/Start asc",
    }
    log.info(
        "Searching %s %s  %s..%s",
        collection,
        product_type or "(any type)",
        start_date,
        end_date,
    )
    resp = requests.get(url, params=params, timeout=TIMEOUT)
    resp.raise_for_status()

    products = [
        Product(
            id=item["Id"],
            name=item["Name"],
            start=item["ContentDate"]["Start"],
            size_bytes=int(item.get("ContentLength", 0)),
            online=bool(item.get("Online", True)),
            footprint=item.get("Footprint"),
        )
        for item in resp.json().get("value", [])
    ]
    log.info("  -> %d product(s)", len(products))
    return products


def pick_closest(products: Iterable[Product], target_date: str) -> Product | None:
    """Choose the product whose acquisition is nearest to ``target_date``."""
    prods = list(products)
    if not prods:
        return None
    target = date(*(int(x) for x in target_date.split("-")))

    def gap(p: Product) -> int:
        d = date(*(int(x) for x in p.date.split("-")))
        return abs((d - target).days)

    return min(prods, key=gap)


# ---------------------------------------------------------------------------
# Download -- credentials required
# ---------------------------------------------------------------------------
def get_access_token(cfg: Config | None = None) -> str:
    """Exchange CDSE username/password for an OAuth2 access token.

    Credentials are read from the environment / ``.env`` and are never logged.
    """
    cfg = cfg or load_config()
    user, password = Config.credentials("CDSE")
    if not user or not password:
        raise MissingCredentials(
            "CDSE credentials not found.\n"
            "  1. Register (free) at https://dataspace.copernicus.eu/\n"
            "  2. Create MRSAC/.env containing:\n"
            "       CDSE_USERNAME=your.email@example.com\n"
            "       CDSE_PASSWORD=your-password\n"
            "  3. Re-run this stage. Catalogue SEARCH works without credentials; "
            "only downloading imagery needs them."
        )

    resp = requests.post(
        cfg["sources"]["copernicus"]["token_url"],
        data={
            "grant_type": "password",
            "username": user,
            "password": password,
            "client_id": "cdse-public",
        },
        timeout=TIMEOUT,
    )
    if resp.status_code == 401:
        raise MissingCredentials(
            "CDSE rejected the credentials in .env (HTTP 401). Check CDSE_USERNAME "
            "(it is your registration EMAIL) and CDSE_PASSWORD, and confirm you can "
            "log in at https://dataspace.copernicus.eu/ ."
        )
    resp.raise_for_status()
    return resp.json()["access_token"]


def download_product(
    product: Product,
    dest_dir: Path,
    cfg: Config | None = None,
    overwrite: bool = False,
) -> Path:
    """Download one product zip, resuming a partial file if present."""
    cfg = cfg or load_config()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / (product.name + ".zip")
    part = dest_dir / (product.name + ".zip.part")

    if target.exists() and not overwrite:
        log.info("Already downloaded: %s (%.2f GB)", target.name, target.stat().st_size / 1e9)
        return target

    if not product.online:
        raise RuntimeError(
            "Product {} is in the CDSE long-term archive and must be staged "
            "before it can be downloaded.".format(product.name)
        )

    token = get_access_token(cfg)
    url = "{}({})/$value".format(cfg["sources"]["copernicus"]["download_url"], product.id)

    resume_from = part.stat().st_size if part.exists() else 0
    headers = {"Authorization": "Bearer " + token}
    if resume_from:
        headers["Range"] = "bytes={}-".format(resume_from)
        log.info("Resuming %s from %.2f GB", product.name, resume_from / 1e9)

    with requests.get(
        url, headers=headers, stream=True, timeout=TIMEOUT, allow_redirects=True
    ) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) + resume_from
        mode = "ab" if (resume_from and r.status_code == 206) else "wb"
        if mode == "wb":
            resume_from = 0
        with open(part, mode) as fh, tqdm(
            total=total or None,
            initial=resume_from,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=product.name[:38],
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))

    part.replace(target)
    log.info("Downloaded %s (%.2f GB)", target.name, target.stat().st_size / 1e9)
    return target


def credentials_available() -> bool:
    """True if CDSE credentials are present (without validating them)."""
    user, pwd = Config.credentials("CDSE")
    return bool(user and pwd)
