"""Reproducible stock-data inputs for historical, educational analysis.

This module only retrieves and normalizes public market data.  It does not
predict future prices or provide investment advice.  Network access is kept
behind an injectable JSON loader so tests and demonstrations can be fully
offline and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from stocklens.analysis import REQUIRED_COLUMNS, validate_stock_data


DEFAULT_TWSE_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
JsonLoader = Callable[[str, float], Any]


class DataSourceError(RuntimeError):
    """Base error for a data source that could not produce usable data."""


class DataFetchError(DataSourceError):
    """Raised when a remote data source cannot be reached or decoded."""


class DataFormatError(DataSourceError, ValueError):
    """Raised when source data cannot be normalized into valid OHLCV rows."""


@dataclass(frozen=True)
class StockDataResult:
    """Normalized data plus provenance for display by the application."""

    data: pd.DataFrame
    source: str
    symbol: str | None = None
    as_of_date: str | None = None
    from_cache: bool = False
    name: str | None = None


_COLUMN_ALIASES = {
    "date": "Date",
    "datetime": "Date",
    "日期": "Date",
    "交易日期": "Date",
    "open": "Open",
    "openingprice": "Open",
    "開盤價": "Open",
    "high": "High",
    "highestprice": "High",
    "最高價": "High",
    "low": "Low",
    "lowestprice": "Low",
    "最低價": "Low",
    "close": "Close",
    "closingprice": "Close",
    "收盤價": "Close",
    "volume": "Volume",
    "tradevolume": "Volume",
    "成交量": "Volume",
    "成交股數": "Volume",
}


def _normalized_column_name(value: object) -> str:
    return re.sub(r"[\s_\-]", "", str(value)).casefold()


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename: dict[object, str] = {}
    targets: dict[str, object] = {}
    for column in frame.columns:
        canonical = _COLUMN_ALIASES.get(_normalized_column_name(column))
        if canonical is None:
            continue
        if canonical in targets:
            raise DataFormatError(
                f"欄位 {targets[canonical]!s} 與 {column!s} 都對應到 {canonical}，無法判定要使用哪一欄"
            )
        targets[canonical] = column
        rename[column] = canonical
    return frame.rename(columns=rename)


def _strip_numeric_separators(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in cleaned.columns:
            cleaned[column] = (
                cleaned[column]
                .astype("string")
                .str.strip()
                .str.replace(",", "", regex=False)
                .replace({"": pd.NA, "--": pd.NA, "---": pd.NA, "N/A": pd.NA})
            )
    return cleaned


_ROC_DATE = re.compile(r"^\s*(\d{2,3})[/\-.](\d{1,2})[/\-.](\d{1,2})\s*$")


def _convert_roc_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert ROC (民國) dates such as ``115/12/01`` to ISO dates.

    Only applied when *every* non-empty Date value is a two- or three-digit
    ROC year, so ordinary ISO or western dates are never reinterpreted.
    """

    if "Date" not in frame.columns:
        return frame
    values = frame["Date"].dropna().astype(str).str.strip()
    values = values[values != ""]
    if values.empty or not values.map(lambda v: bool(_ROC_DATE.match(v))).all():
        return frame

    def to_iso(value: object) -> object:
        match = _ROC_DATE.match(str(value)) if value is not None else None
        if not match:
            return value
        year, month, day = (int(part) for part in match.groups())
        return f"{year + 1911:04d}-{month:02d}-{day:02d}"

    converted = frame.copy()
    converted["Date"] = converted["Date"].map(to_iso)
    return converted


def normalize_ohlcv(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize common English or TWSE Chinese column names to OHLCV.

    Also accepts ROC calendar dates (TWSE exports).  The returned dataframe
    is validated by the same deterministic rules used by the historical
    analysis module and therefore requires at least two distinct dates.
    """

    try:
        frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        frame = _strip_numeric_separators(_convert_roc_dates(_canonicalize_columns(frame)))
        return validate_stock_data(frame)
    except DataFormatError:
        raise
    except (TypeError, ValueError) as exc:
        raise DataFormatError(str(exc)) from exc


class FileCache:
    """Small JSON file cache with deterministic, filesystem-safe keys."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        digest = sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"

    def read(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def write(self, key: str, payload: Mapping[str, Any]) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self._path(key)
            temporary = target.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            temporary.replace(target)
        except OSError as exc:
            raise DataSourceError(f"無法寫入資料快取：{exc}") from exc


def _frame_payload(frame: pd.DataFrame) -> list[dict[str, Any]]:
    serializable = frame.copy()
    serializable["Date"] = serializable["Date"].dt.strftime("%Y-%m-%d")
    return serializable.to_dict(orient="records")


def _csv_cache_key(path: Path) -> str:
    try:
        digest = sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise DataSourceError(f"無法讀取 CSV：{exc}") from exc
    return f"csv:v1:{digest}"


# UTF-8 first; CP950 (Big5) covers CSV files downloaded from the TWSE website.
_CSV_ENCODINGS = ("utf-8-sig", "cp950")


def _decode_csv_bytes(body: bytes) -> str:
    for encoding in _CSV_ENCODINGS:
        try:
            return body.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataSourceError("無法解析 CSV：檔案編碼不是 UTF-8 或 Big5（CP950），請另存為 UTF-8 CSV 後再上傳")


def _read_csv_table(path: Path) -> pd.DataFrame:
    """Read a plain OHLCV CSV or a TWSE 「各日成交資訊」 export.

    TWSE exports are Big5 encoded, start with a title line before the header,
    and end with explanatory note lines.  The header is the first row whose
    names map to both Date and Close; rows after the last complete data row
    that have a single field are treated as notes and dropped.  A short row
    *between* data rows is still an error, so malformed data is never hidden.
    """

    try:
        text = _decode_csv_bytes(path.read_bytes())
    except OSError as exc:
        raise DataSourceError(f"無法讀取 CSV：{exc}") from exc
    try:
        rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise DataSourceError(f"無法解析 CSV：{exc}") from exc

    header_index = None
    for index, row in enumerate(rows[:20]):
        mapped = {_COLUMN_ALIASES.get(_normalized_column_name(cell)) for cell in row}
        if {"Date", "Close"} <= mapped:
            header_index = index
            break
    if header_index is None:
        # No recognizable header: keep the old behaviour so validation explains what is missing.
        try:
            return pd.read_csv(io.StringIO(text))
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataSourceError(f"無法解析 CSV：{exc}") from exc

    header = [cell.strip() for cell in rows[header_index]]
    width = len([name for name in header if name])
    body = rows[header_index + 1 :]
    last_full = max((i for i, row in enumerate(body) if len(row) >= width), default=-1)
    trailing = body[last_full + 1 :]
    if any(len(row) > 1 for row in trailing):
        raise DataSourceError("無法解析 CSV：資料列欄位數與標題列不一致")
    data_rows = body[: last_full + 1]
    if any(len(row) < width for row in data_rows):
        raise DataSourceError("無法解析 CSV：部分資料列欄位不足")

    keep = [i for i, name in enumerate(header) if name]
    return pd.DataFrame(
        [[row[i] if i < len(row) else "" for i in keep] for row in data_rows],
        columns=[header[i] for i in keep],
        dtype="string",
    )


def load_csv_data(
    path: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> StockDataResult:
    """Load, normalize and validate a historical OHLCV CSV file."""

    csv_path = Path(path)
    key = _csv_cache_key(csv_path)
    cache = FileCache(cache_dir) if cache_dir is not None else None
    if cache is not None:
        cached = cache.read(key)
        if cached is not None:
            try:
                frame = normalize_ohlcv(cached["rows"])
                return StockDataResult(frame, source="CSV", from_cache=True)
            except (KeyError, TypeError, DataFormatError):
                pass

    raw = _read_csv_table(csv_path)
    frame = normalize_ohlcv(raw)
    if cache is not None:
        cache.write(key, {"schema_version": 1, "rows": _frame_payload(frame)})
    return StockDataResult(frame, source="CSV")


def _decode_twse_payload(body: bytes, content_type: str = "") -> Any:
    """Decode the TWSE endpoint, which may serve JSON or UTF-8 CSV.

    Although the OpenAPI schema historically described JSON, the production
    endpoint can respond with ``text/csv``.  Supporting both formats keeps the
    data layer compatible without making tests depend on the live service.
    """

    try:
        text = body.decode("utf-8-sig")
    except UnicodeError as exc:
        raise DataFetchError(f"TWSE 回應不是有效的 UTF-8：{exc}") from exc
    if not text.strip():
        raise DataFetchError("TWSE 回應內容為空")

    try:
        return json.loads(text)
    except json.JSONDecodeError as json_error:
        if "csv" not in content_type.casefold() and "," not in text.partition("\n")[0]:
            raise DataFetchError(f"TWSE 回應無法解析為 JSON 或 CSV：{json_error}") from json_error
        try:
            records = list(csv.DictReader(io.StringIO(text)))
        except csv.Error as exc:
            raise DataFetchError(f"TWSE CSV 回應解析失敗：{exc}") from exc
        if not records:
            raise DataFetchError("TWSE CSV 回應沒有資料列")
        return records


def _default_json_loader(url: str, timeout: float) -> Any:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "StockLens/0.1"})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed HTTPS URL by default
            return _decode_twse_payload(
                response.read(),
                response.headers.get("Content-Type", ""),
            )
    except DataFetchError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise DataFetchError(f"TWSE 資料請求失敗：{exc}") from exc


def _load_json_from_http_client(client: Any, url: str, timeout: float) -> Any:
    """Adapt a requests/httpx-style client without requiring either package."""

    try:
        response = client.get(url, timeout=timeout)
        raise_for_status = getattr(response, "raise_for_status", None)
        if callable(raise_for_status):
            raise_for_status()
        decode = getattr(response, "json", None)
        if not callable(decode):
            raise DataFormatError("注入的 HTTP client 回應不支援 json()")
        return decode()
    except DataSourceError:
        raise
    except Exception as exc:
        raise DataFetchError(f"TWSE 資料請求失敗：{exc}") from exc


def _validate_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a one-row market snapshot without inventing a second date."""

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataFormatError(f"TWSE 回應缺少必要欄位：{', '.join(missing)}")
    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    for column in ("Open", "High", "Low", "Close", "Volume"):
        # A stable dtype keeps fresh and JSON-cached results identical.
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("float64")
    if result.isna().any().any():
        raise DataFormatError("TWSE 回應含有空值或無法解析的數字")
    if (result[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise DataFormatError("TWSE 回應中的價格必須大於 0")
    if (result["Volume"] < 0).any():
        raise DataFormatError("TWSE 回應中的成交量不可小於 0")
    if (result["High"] < result[["Open", "Low", "Close"]].max(axis=1)).any():
        raise DataFormatError("TWSE 回應中的最高價不符合 OHLC 規則")
    if (result["Low"] > result[["Open", "High", "Close"]].min(axis=1)).any():
        raise DataFormatError("TWSE 回應中的最低價不符合 OHLC 規則")
    return result.reset_index(drop=True)


def _snapshot_from_record(record: Mapping[str, Any], as_of_date: str) -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            {
                "Date": as_of_date,
                "Open": record.get("OpeningPrice", record.get("開盤價")),
                "High": record.get("HighestPrice", record.get("最高價")),
                "Low": record.get("LowestPrice", record.get("最低價")),
                "Close": record.get("ClosingPrice", record.get("收盤價")),
                "Volume": record.get("TradeVolume", record.get("成交股數")),
            }
        ]
    )
    return _validate_snapshot(_strip_numeric_separators(raw))


def _record_date_or_fallback(record: Mapping[str, Any], fallback: str) -> str:
    """Return an ISO date from an ISO or seven-digit ROC date field."""

    raw = record.get("Date", record.get("日期"))
    if raw is None or not str(raw).strip():
        return fallback
    text = re.sub(r"[^0-9]", "", str(raw))
    if len(text) == 7:
        text = f"{int(text[:3]) + 1911:04d}{text[3:]}"
    try:
        return pd.Timestamp(text).date().isoformat()
    except (TypeError, ValueError) as exc:
        raise DataFormatError(f"TWSE 回應中的日期格式不正確：{raw}") from exc


def fetch_twse_snapshot(
    symbol: str,
    *,
    as_of_date: str | date | None = None,
    timeout: float = 10.0,
    json_loader: JsonLoader | None = None,
    http_client: Any | None = None,
    endpoint: str = DEFAULT_TWSE_URL,
    cache_dir: str | Path | None = None,
) -> StockDataResult:
    """Fetch one TWSE daily snapshot and normalize it to a one-row OHLCV frame.

    ``json_loader`` receives ``(url, timeout)``.  Alternatively,
    ``http_client`` accepts a requests/httpx-style object with ``get()`` and a
    response ``json()`` method.  These injection points keep tests offline.
    The default ``STOCK_DAY_ALL`` endpoint is a
    latest daily market snapshot, not a historical time-series or intraday
    real-time feed.  Because that payload has no trading-date field,
    ``as_of_date`` is caller-supplied provenance and must not be described as a
    date asserted by TWSE; it defaults to the local calendar date.
    """

    normalized_symbol = str(symbol).strip().upper()
    if not normalized_symbol or not re.fullmatch(r"[0-9A-Z]{2,12}", normalized_symbol):
        raise ValueError("股票代號格式不正確")
    if timeout <= 0:
        raise ValueError("timeout 必須大於 0")
    if json_loader is not None and http_client is not None:
        raise ValueError("json_loader 與 http_client 只能擇一使用")
    try:
        snapshot_date = pd.Timestamp(as_of_date or date.today()).date().isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError("as_of_date 必須是有效日期") from exc

    key = f"twse:v1:{endpoint}:{normalized_symbol}:{snapshot_date}"
    cache = FileCache(cache_dir) if cache_dir is not None else None
    if cache is not None:
        cached = cache.read(key)
        if cached is not None:
            try:
                frame = _validate_snapshot(pd.DataFrame(cached["rows"]))
                cached_date = str(cached.get("as_of_date") or snapshot_date)
                return StockDataResult(
                    frame,
                    source="TWSE 公開資料",
                    symbol=normalized_symbol,
                    as_of_date=cached_date,
                    from_cache=True,
                )
            except (KeyError, TypeError, DataFormatError):
                pass

    if http_client is not None:
        loader = lambda url, request_timeout: _load_json_from_http_client(
            http_client, url, request_timeout
        )
    else:
        loader = json_loader or _default_json_loader
    try:
        payload = loader(endpoint, timeout)
    except DataSourceError:
        raise
    except Exception as exc:
        raise DataFetchError(f"TWSE 資料請求失敗：{exc}") from exc
    if not isinstance(payload, list):
        raise DataFormatError("TWSE 回應格式錯誤：預期為股票資料陣列")

    record = next(
        (
            item
            for item in payload
            if isinstance(item, Mapping)
            and str(item.get("Code", item.get("證券代號", ""))).strip().upper() == normalized_symbol
        ),
        None,
    )
    if record is None:
        raise DataFormatError(f"TWSE 回應中找不到股票代號 {normalized_symbol}")
    record_date = _record_date_or_fallback(record, snapshot_date)
    frame = _snapshot_from_record(record, record_date)
    if cache is not None:
        cache.write(
            key,
            {
                "schema_version": 1,
                "as_of_date": record_date,
                "rows": _frame_payload(frame),
            },
        )
    return StockDataResult(
        frame,
        source="TWSE 公開資料",
        symbol=normalized_symbol,
        as_of_date=record_date,
    )
