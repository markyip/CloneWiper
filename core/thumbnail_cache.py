"""
Persistent Thumbnail Cache for CloneWiper.
Stores generated thumbnails in a SQLite database to improve performance on subsequent runs.
"""
import logging
import sqlite3
import threading
import os
import time
from contextlib import contextmanager
from typing import Optional, Tuple, Iterable, Set

logger = logging.getLogger(__name__)

class PersistentThumbnailCache:
    """
    SQLite-backed persistent cache for thumbnails.
    """
    def __init__(self, db_path: str = "thumbnails.db"):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._closed = False
        self._ensure_db()

    def _get_platform_db_path(self) -> str:
        """Get appropriate cache path for the platform."""
        try:
            import platform
            system = platform.system()
            if system == "Windows":
                base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
                if base:
                    cache_dir = os.path.join(base, "CloneWiper")
                    os.makedirs(cache_dir, exist_ok=True)
                    return os.path.join(cache_dir, "thumbnails.db")
            # Fallback for other OS or if env vars missing
            home = os.path.expanduser("~")
            cache_dir = os.path.join(home, ".CloneWiper")
            os.makedirs(cache_dir, exist_ok=True)
            return os.path.join(cache_dir, "thumbnails.db")
        except Exception:
            return "thumbnails.db"

    @contextmanager
    def _connection(self, isolation_level="DEFERRED"):
        """Open a connection and always close it. sqlite3's own context manager does not."""
        conn = sqlite3.connect(self.db_path, timeout=5, isolation_level=isolation_level)
        try:
            yield conn
            if isolation_level is not None:
                conn.commit()
        except Exception:
            if isolation_level is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            conn.close()

    def _ensure_db(self):
        """Initialize the database and tables."""
        if self.db_path == "thumbnails.db":
            self.db_path = self._get_platform_db_path()
            
        with self.lock:
            conn = None
            try:
                conn = sqlite3.connect(self.db_path, timeout=5)
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS thumbnails (
                        path TEXT PRIMARY KEY,
                        mtime_ns INTEGER NOT NULL,
                        size INTEGER NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL,
                        data BLOB NOT NULL,
                        last_access INTEGER NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_last_access ON thumbnails(last_access)")
                conn.commit()
            except Exception as e:
                logger.debug("Error initializing thumbnail cache: %s", e)
            finally:
                if conn is not None:
                    conn.close()

    def get(self, path: str, mtime_ns: int, size: int) -> Optional[bytes]:
        """
        Retrieve thumbnail from cache if it matches path, mtime, and size.
        Returns raw JPEG bytes or None.
        """
        entry = self.get_entry(path, mtime_ns, size)
        if entry is None:
            return None
        return entry[0]

    def get_entry(self, path: str, mtime_ns: int, size: int) -> Optional[Tuple[bytes, int, int]]:
        """Return cached JPEG bytes plus the stored width and height."""
        with self.lock:
            if self._closed:
                return None
            try:
                abs_path = os.path.abspath(path)
                with self._connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT data, width, height, last_access FROM thumbnails WHERE path=? AND mtime_ns=? AND size=?",
                        (abs_path, mtime_ns, size)
                    )
                    row = cursor.fetchone()
                    if row:
                        now = int(time.time())
                        last_access = row[3] or 0
                        # Avoid turning every cache hit into a write during large thumbnail bursts.
                        try:
                            if now - last_access > 3600:
                                conn.execute(
                                    "UPDATE thumbnails SET last_access=? WHERE path=?",
                                    (now, abs_path)
                                )
                        except Exception:
                            pass
                        return row[0], int(row[1]), int(row[2])
            except Exception:
                return None
        return None

    def put(self, path: str, mtime_ns: int, size: int, width: int, height: int, data: bytes):
        """Store thumbnail in cache."""
        with self.lock:
            if self._closed:
                return
            try:
                abs_path = os.path.abspath(path)
                now = int(time.time())
                with self._connection() as conn:
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO thumbnails (path, mtime_ns, size, width, height, data, last_access)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (abs_path, mtime_ns, size, width, height, data, now)
                    )
            except Exception as e:
                logger.debug("Error saving to thumbnail cache: %s", e)

    def remove_many(self, paths: Iterable[str]):
        """Remove cache rows for files that no longer need thumbnails."""
        with self.lock:
            if self._closed:
                return
            try:
                abs_paths = [(os.path.abspath(path),) for path in paths]
                if not abs_paths:
                    return
                with self._connection() as conn:
                    conn.executemany("DELETE FROM thumbnails WHERE path=?", abs_paths)
            except Exception as e:
                logger.debug("Error removing thumbnails from cache: %s", e)

    def restrict_to_extensions(self, extensions: Iterable[str]):
        """Remove rows whose file extension is no longer persistently cached."""
        allowed: Set[str] = {ext.lower() for ext in extensions}
        if not allowed:
            return
        with self.lock:
            if self._closed:
                return
            try:
                with self._connection() as conn:
                    # Filter in SQL rather than pulling every row into Python: on a large
                    # cache the old approach fetched and re-checked every path client-side.
                    conditions = " AND ".join("LOWER(path) NOT LIKE ?" for _ in allowed)
                    params = [f"%{ext}" for ext in allowed]
                    conn.execute(f"DELETE FROM thumbnails WHERE {conditions}", params)
            except Exception as e:
                logger.debug("Error pruning thumbnail cache by extension: %s", e)

    def cleanup(self, max_days=30, vacuum=False):
        """Remove old entries."""
        with self.lock:
            if self._closed:
                return
            try:
                cutoff = int(time.time()) - (max_days * 86400)
                with self._connection() as conn:
                    conn.execute("DELETE FROM thumbnails WHERE last_access < ?", (cutoff,))
                # VACUUM must be outside a transaction
                if vacuum:
                    with self._connection(isolation_level=None) as conn:
                        conn.execute("VACUUM")
            except Exception as e:
                logger.debug("Error cleaning thumbnail cache: %s", e)

    def erase(self):
        """Delete every thumbnail but keep accepting new ones this session."""
        with self.lock:
            if self._closed:
                return
            try:
                with self._connection() as conn:
                    conn.execute("DELETE FROM thumbnails")
                with self._connection(isolation_level=None) as conn:
                    conn.execute("VACUUM")
            except Exception as e:
                logger.debug("Error erasing thumbnail cache: %s", e)

    def clear(self):
        """Forget the cache for good and delete its files."""
        import gc
        with self.lock:
            self._closed = True
            db_path = self.db_path
        gc.collect()
        with self.lock:
            removed = self._remove_db_files(db_path)
            if removed:
                return
            try:
                with self._connection() as conn:
                    conn.execute("DELETE FROM thumbnails")
                with self._connection(isolation_level=None) as conn:
                    conn.execute("VACUUM")
            except Exception as e:
                logger.debug("Error clearing thumbnail cache: %s", e)
            self._remove_db_files(db_path)

    def _remove_db_files(self, db_path: str) -> bool:
        removed_main = False
        for suffix in ("", "-wal", "-shm"):
            try:
                os.remove(db_path + suffix)
                if suffix == "":
                    removed_main = True
            except FileNotFoundError:
                if suffix == "":
                    removed_main = True
            except OSError as e:
                logger.debug("Could not remove thumbnail cache %s: %s", db_path + suffix, e)
        return removed_main
