"""
CloneWiper - Core Scanning Engine

This module contains all UI-independent core logic, including:
    - File scanning and collection
    - Duplicate file grouping
    - MD5 and perceptual hash calculation
    - SQLite cache management
    - Quick selection strategy calculation

Design Philosophy:
    The core engine is completely independent of UI frameworks and communicates with UI through callback functions.
    This allows the same core logic to be reused by Qt UI or CLI interfaces.

Main Classes:
    - ScanEngine: Main scanning engine class
    - FileItem: File item data class
    - Group: Duplicate file group data class

Author: Mark Yip
Version: 2.0
"""
import os
import stat
import logging
import threading
import hashlib
import sqlite3
import time
import atexit
from functools import lru_cache
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import dataclass
from typing import Dict, List, Set, Optional, Callable, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
import sys
import math
import re

logger = logging.getLogger(__name__)

# Trailing copy markers only. Camera names like IMG_0001 must stay intact.
_COPY_SUFFIX_RE = re.compile(r"(?i)(?:[ _-]copy|\s*\(\d+\))+$")

# Try to import psutil for advanced CPU detection (hybrid architecture support)
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

# Optional dependencies
try:
    import imagehash  # type: ignore[reportMissingImports]
    from PIL import Image, ImageFile
    IMAGEHASH_AVAILABLE = True
    PIL_AVAILABLE = True
    # Allow loading truncated images (common with some JPEG files)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    try:
        from PIL import Image, ImageFile
        PIL_AVAILABLE = True
        # Allow loading truncated images (common with some JPEG files)
        ImageFile.LOAD_TRUNCATED_IMAGES = True
    except ImportError:
        PIL_AVAILABLE = False

if PIL_AVAILABLE:
    Image.MAX_IMAGE_PIXELS = 200000000  # 200 megapixels

# OpenCV for ORB/SSIM/SIFT verification (optional)
# Import at module level and suppress warnings globally
try:
    import cv2
    # Suppress OpenCV warnings globally (10-bit TIFF, RAW files, etc.)
    # Set log level to ERROR (3) to suppress WARN messages
    try:
        cv2.setLogLevel(3)  # 0=DEBUG, 1=INFO, 2=WARN, 3=ERROR, 4=SILENT
    except:
        pass  # If setLogLevel fails, continue anyway
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

# ONNX Runtime for AI embedding-based similarity verification (optional)
try:
    import onnxruntime  # type: ignore[reportMissingImports]
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False

# SSCD ResNet50 (sscd_disc_mixup), the copy-detection model recommended by Meta.
# It replaces the ImageNet classifier: the descriptor is trained to match copies
# (resize, JPEG, mild crops) and to stay apart for unrelated images.
# Square 320 input is the GPU-friendly preprocessing from the SSCD README.
# Thresholds were checked on synthetic copies, a crop, a recolor, and an unrelated image.
EMBEDDING_MODEL_URL = "https://huggingface.co/nutszebra/sscd_onnx/resolve/main/sscd_disc_mixup.onnx"
EMBEDDING_MODEL_FILENAME = "sscd_disc_mixup.onnx"
EMBEDDING_MODEL_SHA256 = "e65e2a5b9a5e44a0b0f011bddaa6f28621021f6120ca7ce8b526c19f2f6156f8"
EMBEDDING_MODEL_APPROX_SIZE_MB = 98
EMBEDDING_INPUT_SIZE = 320
EMBEDDING_SIMILARITY_THRESHOLD = 0.70
EMBEDDING_COLOR_SIMILARITY_THRESHOLD = 0.68  # rejects a recolored lookalike; a mild crop still passes
# Final look-alike check for perceptual matches, on 64x64 miniatures. Measured:
# JPEG q30, 1/6 size, +8% brightness and a 1% photo crop stay under 0.05 per
# region; other pages of text correlate below 0.86 and copies above 0.93.
VISUAL_REGION_TOLERANCE = 0.07
VISUAL_MIN_CORRELATION = 0.90
VISUAL_ASPECT_TOLERANCE = 0.05
EMBEDDING_MEAN = (0.485, 0.456, 0.406)
EMBEDDING_STD = (0.229, 0.224, 0.225)


def get_embedding_model_dir() -> str:
    """Return (and create) the local cache directory for downloaded ML models."""
    try:
        import platform
        system = platform.system()
        if system == "Windows":
            base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
            if base:
                model_dir = os.path.join(base, "CloneWiper", "models")
                os.makedirs(model_dir, exist_ok=True)
                return model_dir
        home = os.path.expanduser("~")
        model_dir = os.path.join(home, ".CloneWiper", "models")
        os.makedirs(model_dir, exist_ok=True)
        return model_dir
    except Exception:
        return os.path.join(os.getcwd(), "models")


def get_embedding_model_path() -> str:
    return os.path.join(get_embedding_model_dir(), EMBEDDING_MODEL_FILENAME)


def is_embedding_model_downloaded() -> bool:
    """Check whether the embedding model is already cached locally (and not truncated)."""
    path = get_embedding_model_path()
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 80_000_000:
            return False
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest() == EMBEDDING_MODEL_SHA256
    except Exception:
        return False


def download_embedding_model(progress_callback: Optional[Callable[[float], None]] = None) -> bool:
    """Download the pretrained embedding model to the local cache, validating it loads
    before committing. Safe to call from a background thread. Returns True on success."""
    import urllib.request

    dest = get_embedding_model_path()
    tmp_dest = dest + ".part"
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        def _reporthook(block_num, block_size, total_size):
            if progress_callback and total_size > 0:
                downloaded = block_num * block_size
                try:
                    progress_callback(min(1.0, downloaded / total_size))
                except Exception:
                    pass

        urllib.request.urlretrieve(EMBEDDING_MODEL_URL, tmp_dest, _reporthook)

        # Validate before committing: a corrupt/partial download should not silently
        # become "the model is ready".
        try:
            digest = hashlib.sha256()
            with open(tmp_dest, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != EMBEDDING_MODEL_SHA256:
                logger.warning("Downloaded embedding model failed the checksum")
                os.remove(tmp_dest)
                return False
            import onnxruntime as ort
            ort.InferenceSession(tmp_dest, providers=["CPUExecutionProvider"])
        except Exception as e:
            logger.warning(f"Downloaded embedding model failed validation: {e}")
            os.remove(tmp_dest)
            return False

        os.replace(tmp_dest, dest)
        return True
    except Exception as e:
        logger.warning(f"Failed to download embedding model: {e}")
        try:
            if os.path.exists(tmp_dest):
                os.remove(tmp_dest)
        except Exception:
            pass
        return False


@dataclass
class FileItem:
    """Represents a single file in a duplicate group."""
    path: str
    size: int
    mtime: float
    file_type: str  # 'image', 'video', 'audio', 'pdf', 'epub'
    metadata: str = ""  # Resolution/duration/bitrate (computed async)
    hash_value: str = ""  # MD5 or pHash


@dataclass
class Group:
    """Represents a group of duplicate files."""
    id: str  # Hash value
    files: List[FileItem]
    total_size: int = 0


class UnionFind:
    """Disjoint-set union with path compression and union by rank."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def groups(self) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = defaultdict(list)
        for x in self.parent:
            result[self.find(x)].append(x)
        return dict(result)


def hash_to_int(text: Optional[str]) -> Optional[int]:
    """Hex hash as an integer, so distances are plain bit counts."""
    try:
        value = int(text, 16) if text else None
        return value if value is None or value < 1 << 64 else None
    except (TypeError, ValueError):
        return None


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# Eight interleaved bands that split 64 bits. Two hashes at most 7 bits apart
# always agree on at least one whole band, so bucketing never loses a true match.
_BAND_MASKS = tuple(sum(1 << (band + 8 * step) for step in range(8)) for band in range(8))


def _count_bits(values: 'np.ndarray') -> 'np.ndarray':
    """Set bits in each uint64."""
    import numpy as np
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    u = np.uint64
    values = values - ((values >> u(1)) & u(0x5555555555555555))
    values = (values & u(0x3333333333333333)) + ((values >> u(2)) & u(0x3333333333333333))
    values = (values + (values >> u(4))) & u(0x0F0F0F0F0F0F0F0F)
    with np.errstate(over="ignore"):
        return (values * u(0x0101010101010101)) >> u(56)


def candidate_hash_pairs(hashes: Dict[str, int], max_distance: int, stop: Callable[[], bool] = lambda: False):
    """Yield each pair of keys whose 64-bit hashes differ by at most max_distance bits.

    Every pair inside a bucket is compared, however large the library is. Earlier
    versions sampled big buckets and missed real copies in them.
    """
    import numpy as np
    keys = list(hashes)
    if len(keys) < 2:
        return
    values = np.array([hashes[key] for key in keys], dtype=np.uint64)
    order_all = np.arange(len(keys))
    bands = _BAND_MASKS if len(keys) > 2000 else (0,)  # Small sets compare everything.
    for band, mask in enumerate(bands):
        masked = values & np.uint64(mask)
        order = order_all[np.argsort(masked, kind="stable")]
        edges = np.flatnonzero(np.diff(masked[order])) + 1
        for bucket in np.split(order, edges):
            if len(bucket) < 2:
                continue
            members = values[bucket]
            for start in range(0, len(bucket) - 1, 512):
                if stop():
                    return
                rows = members[start:start + 512]
                differing = rows[:, None] ^ members[None, start:]
                near = np.triu(_count_bits(differing) <= max_distance, k=1)
                for row, column in zip(*np.nonzero(near)):
                    difference = int(differing[row, column])
                    # Report a pair only in the first band that both hashes share.
                    if any(not difference & earlier for earlier in bands[:band]):
                        continue
                    yield keys[bucket[start + row]], keys[bucket[start + column]]


def star_clusters(members: List[str], linked: Callable[[str, str], bool]) -> List[List[str]]:
    """Split members into clusters where every item matches the cluster's first item.

    Plain union-find chains A~B~C into one group even when A and C differ. Here
    each member must match the group's reference, and whatever does not match
    gets its own chance to form a group instead of being dropped.
    """
    clusters = []
    remaining = list(members)
    while remaining:
        reference, rest = remaining[0], remaining[1:]
        cluster, remaining = [reference], []
        for item in rest:
            (cluster if linked(reference, item) else remaining).append(item)
        clusters.append(cluster)
    return clusters


def merge_overlapping_groups(*sources: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Combine groups that share a file, so no file is listed in two groups."""
    merged: Dict[str, List[str]] = {}
    owner: Dict[str, str] = {}
    for groups in sources:
        for group_id, files in groups.items():
            files = list(dict.fromkeys(files))
            hits = list(dict.fromkeys(owner[path] for path in files if path in owner))
            target = hits[0] if hits else group_id
            if not hits:
                while target in merged:
                    target += "_"
            combined = list(merged.get(target, []))
            for other in hits[1:]:
                combined.extend(merged.pop(other))
            combined = list(dict.fromkeys(combined + files))
            merged[target] = combined
            for path in combined:
                owner[path] = target
    return {group_id: files for group_id, files in merged.items() if len(files) > 1}


class ScanEngine:
    """
    Core scanning and grouping engine (no UI dependencies).
    Uses callbacks for progress reporting instead of direct UI updates.
    """
    
    # File type extensions (same as original)
    IMAGE_EXTENSIONS = {
        '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp', '.ico', '.svg',
        '.cr2', '.crw', '.nef', '.nrw', '.arw', '.sr2', '.srf', '.srw', '.orf', '.raf',
        '.rw2', '.dng', '.raw', '.pef', '.ptx', '.rwl', '.3fr', '.ari', '.bay', '.cap',
        '.eip', '.iiq', '.cine', '.dcs', '.dcr', '.drf', '.erf', '.fff', '.mef', '.mos',
        '.mrw', '.r3d', '.rwz', '.x3f',
    }
    
    RAW_EXTENSIONS = {
        '.cr2', '.crw', '.nef', '.nrw', '.arw', '.sr2', '.srf', '.srw', '.orf', '.raf',
        '.rw2', '.dng', '.raw', '.pef', '.ptx', '.rwl', '.3fr', '.ari', '.bay', '.cap',
        '.eip', '.iiq', '.cine', '.dcs', '.dcr', '.drf', '.erf', '.fff', '.mef', '.mos',
        '.mrw', '.r3d', '.rwz', '.x3f',
    }
    
    VIDEO_EXTENSIONS = {
        '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v', '.mpg', '.mpeg',
        '.3gp', '.3g2', '.ts', '.mts', '.m2ts', '.vob', '.ogv', '.rm', '.rmvb'
    }
    
    AUDIO_EXTENSIONS = {
        '.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma', '.opus', '.alac', '.ape',
        '.aiff', '.mid', '.midi'
    }
    
    PDF_EXTENSIONS = {'.pdf'}
    EPUB_EXTENSIONS = {'.epub', '.mobi', '.azw3'}
    
    # Combined set of all supported extensions
    SUPPORTED_EXTENSIONS = (
        IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | 
        PDF_EXTENSIONS | EPUB_EXTENSIONS
    )
    
    def __init__(
        self,
        progress_callback: Optional[Callable[[str], None]] = None,
        status_callback: Optional[Callable[[str], None]] = None,
        results_callback: Optional[Callable[[Dict[str, List[str]]], None]] = None,
    ):
        """
        Initialize engine.
        
        Args:
            progress_callback: Called with progress value (0.0-1.0) during scan
            status_callback: Called with status message string
            results_callback: Called with duplicate_groups dict when scan completes
        """
        self.progress_callback = progress_callback or (lambda v: None)
        self.status_callback = status_callback or (lambda s: None)
        self.results_callback = results_callback or (lambda d: None)
        
        # Scan state
        self.scan_cancelled = False
        self.files_scanned = 0
        self.total_files = 0
        
        # Dynamic CPU detection for hybrid architecture (P-cores and E-cores)
        cpu_info = self._detect_cpu_architecture()
        logical_cores = cpu_info['logical_cores']
        physical_cores = cpu_info['physical_cores']
        p_cores = cpu_info.get('p_cores', physical_cores)  # Performance cores
        e_cores = cpu_info.get('e_cores', 0)  # Efficiency cores
        is_hybrid = cpu_info.get('is_hybrid', False)
        
        # Optimize thread pool size based on CPU architecture
        if is_hybrid and p_cores > 0:
            # Hybrid CPU (e.g., Intel 12th/13th gen): Use P-cores for CPU-intensive, all cores for I/O-intensive
            # For I/O-bound tasks (file reading, hash calculation), we can use all cores (P + E)
            # For CPU-bound tasks, prefer P-cores
            # i5-13600: 6 P-cores + 8 E-cores = 14 physical, 20 logical
            # I/O-intensive: Use all logical cores (P + E with hyperthreading)
            # CPU-intensive: Use P-cores * 2 (hyperthreading)
            self.max_workers = min(32, max(8, logical_cores))  # Use all logical cores for I/O
            # Hash calculation is I/O-intensive, use all cores but cap for memory safety
            self.hash_workers = min(32, max(16, logical_cores))
            logger.debug(f"DEBUG: Hybrid CPU detected - P-cores: {p_cores}, E-cores: {e_cores}, Logical: {logical_cores}")
            logger.debug(f"DEBUG: Using {self.max_workers} workers for general tasks, {self.hash_workers} for hash calculation")
        else:
            # Standard CPU: Use 2x logical cores for I/O-intensive tasks
            cpu_count = logical_cores
            self.max_workers = min(32, max(8, cpu_count * 2))
            self.hash_workers = min(32, max(16, cpu_count * 2))
            logger.debug(f"DEBUG: Standard CPU detected - {logical_cores} logical cores")
            logger.debug(f"DEBUG: Using {self.max_workers} workers for general tasks, {self.hash_workers} for hash calculation")
        
        # Batch cache write queue to reduce lock contention
        self._cache_write_queue = []
        self._cache_write_lock = threading.Lock()
        self._cache_write_batch_size = 200  # Batch size for SQLite cache writes
        self._cache_write_timer = None
        
        # Batch I/O optimization: Pre-read file data to memory
        # This reduces I/O wait time by prefetching files while hash calculation is in progress
        self._file_prefetch_cache = {}  # file_path -> (file_data_bytes, timestamp)
        self._file_prefetch_lock = threading.Lock()
        # Optimized for large datasets (10K+ images): Increased cache limits
        self._file_prefetch_max_size = 500  # Maximum number of files to cache in memory (up from 100)
        self._file_prefetch_max_bytes = 2048 * 1024 * 1024  # Maximum 2GB cache size (up from 500MB)
        self._file_prefetch_enabled = False  # Off: no background prefetch threads / extra I/O
        
        # Results
        self.file_groups: Dict[str, List[str]] = defaultdict(list)
        self.file_groups_raw: Dict[str, List[str]] = {}
        
        # Cache settings
        self.phash_cache_enabled = True
        self.md5_cache_enabled = True
        self.use_imagehash = False
        self.use_multi_hash = False  # True for multi-algorithm, False for single algorithm
        
        # Advanced hash accuracy settings
        # Hamming Distance Threshold:
        #   Hamming distance measures the number of differing bits between two hash values.
        #   For 64-bit perceptual hashes, the maximum distance is 64 (completely different).
        #   - Threshold of 4 means up to 4 bits can differ (93.75% similarity required)
        #   - Lower values (1-3): Very strict matching, very few false positives, may miss some duplicates
        #   - Higher values (5-12): More lenient matching, catches more duplicates, may include false positives
        #   Example: If hash1 = "a1b2c3d4" and hash2 = "a1b2c3d5", they differ by 1 bit (distance = 1)
        self.hamming_threshold = 4  # Hamming distance threshold (set to 4 for stricter matching)
        self.min_agreement = 3  # Minimum algorithms that must agree (default: 3 out of 4)
        # Perceptual hashes only use a 256px edge. Decoding any larger is discarded
        # by the hash functions, so the loader stops at this size.
        self.hash_image_size = 256
        self._file_stat_cache: Dict[str, Tuple[int, float]] = {}
        self._image_dimension_cache: Dict[str, Tuple[float, int, int]] = {}
        self._file_stat_lock = threading.Lock()
        
        self.use_opencv_verification = False  # Use OpenCV for final verification (False/None, 'ssim', 'orb', 'sift')
        self.opencv_verification_method = None  # 'ssim', 'orb', or 'sift' (None = disabled)
        
        # Deferred ORB verification: For large datasets, optionally defer ORB to deletion time
        # DEFAULT: False - since users review thumbnails anyway, ORB during scan filters false positives earlier
        # Set to True only if skipping visual review and want faster scan at cost of manual verification later
        self.defer_orb_verification = False  # Default: False (verify during scan)
        
        # ORB GPU acceleration settings
        # CUDA support disabled (using CPU only)
        self.use_orb_gpu = False
        
        # ORB descriptor cache for faster verification
        self._orb_cache = {}  # file_path -> (keypoints, descriptors)
        self._orb_cache_lock = threading.Lock()
        self._orb_cache_max_size = 1000  # Maximum cached ORB descriptors to prevent unbounded growth

        # AI embedding verification (alternative to ORB/SSIM/SIFT, method='embedding')
        self.embedding_similarity_threshold = EMBEDDING_SIMILARITY_THRESHOLD
        self.embedding_color_similarity_threshold = EMBEDDING_COLOR_SIMILARITY_THRESHOLD
        self._embedding_session = None  # Lazily-loaded onnxruntime.InferenceSession
        self._embedding_session_failed = False  # Sticky flag to avoid retrying a broken session every pair
        self._embedding_provider = ""
        self._embedding_cache: 'OrderedDict[str, object]' = OrderedDict()  # file_path -> (embedding, color signature)
        self._embedding_cache_max_size = 20000
        self._embedding_cache_lock = threading.Lock()
        self._embedding_infer_lock = threading.Lock()

        # Small colour miniatures that confirm perceptual-hash matches
        self._visual_cache = {}
        self._visual_cache_lock = threading.Lock()

        # Persistent cache DB
        self._phash_db = None
        self._phash_db_lock = threading.Lock()
        self._phash_db_path = self._get_default_phash_db_path()
        # Debug: Always log the database path being used
        logger.debug(f"DEBUG: Cache database path: {self._phash_db_path}")
        self._cache_db_ro_local = None
        
        # Cache stats
        self._phash_stats_lock = threading.Lock()
        self._phash_cache_lookups = 0
        self._phash_cache_hits = 0
        self._phash_cache_misses = 0
        self._phash_cache_puts = 0
        self._md5_cache_lookups = 0
        self._md5_cache_hits = 0
        self._md5_cache_misses = 0
        self._md5_cache_puts = 0
        
        try:
            atexit.register(lambda: self._close_phash_db())
        except Exception:
            pass

        self._last_progress_report_time = 0.0

    def _progress_update_interval(self, total: int) -> int:
        """Choose a progress reporting stride based on workload size."""
        if total < 100:
            return 1
        if total < 1000:
            return 10
        return min(max(1, total // 100), 5000)

    def _begin_scan_phase(self, phase_num: int, total_phases: int, detail: str) -> None:
        """Reset phase progress and show the first status line."""
        self._last_progress_report_time = 0.0
        self.progress_callback(0.0)
        self._report_scan_progress(phase_num, total_phases, 0.0, detail, force=True)

    def _report_scan_progress(
        self,
        phase_num: int,
        total_phases: int,
        phase_progress: float,
        detail: str,
        *,
        force: bool = False,
        min_interval: float = 0.1,
        log_debug: bool = True,
    ) -> None:
        """Update UI status/progress with time-based throttling and debug logging."""
        phase_progress = max(0.0, min(1.0, phase_progress))
        pct = int(phase_progress * 100)
        if log_debug:
            logger.debug(
                "Phase %d/%d (%d%%): %s",
                phase_num,
                total_phases,
                pct,
                detail,
            )
        now = time.time()
        if not force and (now - self._last_progress_report_time) < min_interval:
            return
        self._last_progress_report_time = now
        self.progress_callback(phase_progress)
        self.status_callback(f"{phase_num}/{total_phases} Scanning: {detail}")
    
    def _detect_cpu_architecture(self) -> Dict[str, int]:
        """
        Detect CPU architecture, including hybrid CPUs (P-cores and E-cores).
        
        Returns:
            Dict with keys: logical_cores, physical_cores, p_cores, e_cores, is_hybrid
        """
        logical_cores = os.cpu_count() or 4
        physical_cores = logical_cores
        p_cores = logical_cores
        e_cores = 0
        is_hybrid = False
        
        if PSUTIL_AVAILABLE:
            try:
                # Get physical core count
                physical_cores = psutil.cpu_count(logical=False) or logical_cores
                
                # Try to detect hybrid architecture (Intel 12th/13th gen, Apple M-series)
                # On Windows, we can use CPU model name to detect core types
                try:
                    import platform
                    if platform.system() == 'Windows':
                        import subprocess
                        result = subprocess.run(
                            ['wmic', 'cpu', 'get', 'name'],
                            capture_output=True,
                            text=True,
                            timeout=2
                        )
                        if result.returncode == 0:
                            cpu_name = result.stdout.lower()
                            # Intel 12th/13th/14th gen hybrid architecture indicators
                            if any(x in cpu_name for x in ['12th gen', '13th gen', '14th gen', 'intel core i5-13', 'intel core i7-13', 'intel core i9-13', 'intel core i5-14', 'intel core i7-14', 'intel core i9-14']):
                                is_hybrid = True
                                # Common configurations:
                                # i5-13600: 6P + 8E = 14 physical, 20 logical
                                # i7-13700: 8P + 8E = 16 physical, 24 logical
                                # i9-13900: 8P + 16E = 24 physical, 32 logical
                                if 'i5-13' in cpu_name or 'i5-14' in cpu_name:
                                    p_cores = 6
                                    e_cores = 8
                                elif 'i7-13' in cpu_name or 'i7-14' in cpu_name:
                                    p_cores = 8
                                    e_cores = 8
                                elif 'i9-13' in cpu_name or 'i9-14' in cpu_name:
                                    p_cores = 8
                                    e_cores = 16
                                logger.debug(f"DEBUG: Detected hybrid CPU by model name - P: {p_cores}, E: {e_cores}, Logical: {logical_cores}")
                    elif platform.system() == 'Darwin':  # macOS
                        # Apple Silicon (M1/M2/M3) are hybrid but handled differently
                        cpu_name = platform.processor().lower()
                        if 'apple' in cpu_name or 'arm' in cpu_name:
                            # Apple Silicon typically has performance and efficiency cores
                            # M1: 4P + 4E, M2: 4P + 4E, M3: 4P + 4E
                            is_hybrid = True
                            p_cores = 4
                            e_cores = 4
                except Exception as e:
                    logger.debug(f"DEBUG: CPU model detection error: {e}")
                    
            except Exception as e:
                logger.debug(f"DEBUG: CPU detection error: {e}")
        
        return {
            'logical_cores': logical_cores,
            'physical_cores': physical_cores,
            'p_cores': p_cores,
            'e_cores': e_cores,
            'is_hybrid': is_hybrid
        }
    
    def _get_system_dirs(self) -> set:
        """Get platform-specific system directories to skip during scanning."""
        import platform
        system = platform.system()
        if system == "Windows":
            return {
                'windows', '$recycle.bin', 'system volume information',
                'recovery', 'program files', 'program files (x86)'
            }
        elif system == "Darwin":  # macOS
            return {
                '.ds_store', 'library', 'system', 'applications',
                'users', 'volumes', 'cores', 'private', 'usr', 'bin',
                'sbin', 'opt', 'dev', 'etc', 'tmp', 'var', 'net'
            }
        else:
            return set()
    
    def _get_default_phash_db_path(self) -> str:
        """Choose a writable cache location (cross-platform).
        
        Always uses platform-specific cache directories to ensure EXE and main.py use the same database.
        """
        import platform
        
        # Always try platform-specific cache directories first (same for EXE and main.py)
        try:
            system = platform.system()
            if system == "Windows":
                base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
                if base:
                    cache_dir = os.path.join(base, "CloneWiper")
                    os.makedirs(cache_dir, exist_ok=True)
                    db_path = os.path.join(cache_dir, "phash_cache.sqlite3")
                    # Debug: Log the database path being used
                    if hasattr(self, '_debug_mode') and self._debug_mode:
                        logger.debug(f"DEBUG: Using cache DB path: {db_path}")
                    return db_path
            elif system == "Darwin":  # macOS
                cache_dir = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "CloneWiper")
                os.makedirs(cache_dir, exist_ok=True)
                db_path = os.path.join(cache_dir, "phash_cache.sqlite3")
                if hasattr(self, '_debug_mode') and self._debug_mode:
                    logger.debug(f"DEBUG: Using cache DB path: {db_path}")
                return db_path
        except Exception as e:
            # Log error but continue to fallback
            logger.debug(f"DEBUG: Failed to use platform cache directory: {e}")
        
        # Fallback: Use user's home directory (works for both EXE and main.py)
        try:
            home = os.path.expanduser("~")
            if home:
                cache_dir = os.path.join(home, ".CloneWiper")
                os.makedirs(cache_dir, exist_ok=True)
                db_path = os.path.join(cache_dir, "phash_cache.sqlite3")
                logger.debug(f"DEBUG: Using fallback cache DB path: {db_path}")
                return db_path
        except Exception as e:
            logger.debug(f"DEBUG: Fallback to home directory failed: {e}")
        
        # Last resort: current directory (not recommended, but ensures it works)
        try:
            db_path = os.path.abspath("phash_cache.sqlite3")
            logger.debug(f"DEBUG: Using last resort cache DB path: {db_path}")
            return db_path
        except Exception:
            return "phash_cache.sqlite3"
    
    def _ensure_phash_db(self):
        """Lazy-init SQLite DB (thread-safe)."""
        if self._phash_db is not None:
            return
        with self._phash_db_lock:
            if self._phash_db is not None:
                return
            try:
                conn = sqlite3.connect(self._phash_db_path, timeout=30, check_same_thread=False)
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                except Exception:
                    pass
                
                # Check if table exists and has correct structure
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='phash_cache'")
                table_exists = cursor.fetchone() is not None
                
                if table_exists:
                    # Check PRIMARY KEY structure
                    cursor.execute("PRAGMA table_info(phash_cache)")
                    columns = cursor.fetchall()
                    pk_columns = [col[1] for col in columns if col[5] >= 1]  # col[5] is pk flag (1, 2, ...)
                    logger.debug(f"DEBUG: phash_cache PK columns: {pk_columns}")
                    
                    # If PRIMARY KEY is only (path), need to migrate to (path, algo)
                    if len(pk_columns) == 1 and pk_columns[0] == 'path':
                        try:
                            logger.debug("DEBUG: Migrating phash_cache table structure from PRIMARY KEY (path) to PRIMARY KEY (path, algo)...")
                            # Step 0: Clean up any failed previous migration attempt
                            cursor.execute("DROP TABLE IF EXISTS phash_cache_new")
                            # Step 1: Create new table
                            cursor.execute("""
                                CREATE TABLE phash_cache_new (
                                    path TEXT NOT NULL,
                                    size INTEGER NOT NULL,
                                    mtime_ns INTEGER NOT NULL,
                                    algo TEXT NOT NULL,
                                    hash TEXT NOT NULL,
                                    updated INTEGER NOT NULL,
                                    PRIMARY KEY (path, algo)
                                )
                            """)
                            logger.debug("DEBUG: Copying data to new table (this may take a moment for large databases)...")
                            cursor.execute("""
                                INSERT INTO phash_cache_new (path, size, mtime_ns, algo, hash, updated)
                                SELECT path, size, mtime_ns, algo, hash, updated
                                FROM phash_cache
                            """)
                            migrated_count = cursor.rowcount
                            logger.debug(f"DEBUG: Data copy finished, {migrated_count} rows copied. Pruning and renaming...")
                            # Step 3: Drop old table
                            cursor.execute("DROP TABLE phash_cache")
                            # Step 4: Rename new table
                            cursor.execute("ALTER TABLE phash_cache_new RENAME TO phash_cache")
                            # Step 5: Recreate indexes
                            cursor.execute("CREATE INDEX IF NOT EXISTS idx_phash_updated ON phash_cache(updated)")
                            cursor.execute("CREATE INDEX IF NOT EXISTS idx_phash_path_algo ON phash_cache(path, algo)")
                            conn.commit()
                            logger.debug(f"DEBUG: Migration completed successfully. Migrated {migrated_count} entries.")
                        except Exception as migrate_error:
                            logger.debug(f"DEBUG: Migration failed: {migrate_error}")
                            conn.rollback()
                            # Continue with old structure - backward compatibility will handle it
                else:
                    # Table doesn't exist, create with correct structure
                    conn.execute(
                        """
                        CREATE TABLE phash_cache (
                            path TEXT NOT NULL,
                            size INTEGER NOT NULL,
                            mtime_ns INTEGER NOT NULL,
                            algo TEXT NOT NULL,
                            hash TEXT NOT NULL,
                            updated INTEGER NOT NULL,
                            PRIMARY KEY (path, algo)
                        )
                        """
                    )
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_phash_updated ON phash_cache(updated)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_phash_path_algo ON phash_cache(path, algo)")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS md5_cache (
                        path TEXT PRIMARY KEY,
                        size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        hash TEXT NOT NULL,
                        updated INTEGER NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_md5_updated ON md5_cache(updated)")
                conn.commit()
                self._phash_db = conn
            except Exception:
                self._phash_db = None
                self.phash_cache_enabled = False
                self.md5_cache_enabled = False
    
    def _get_cache_db_ro(self):
        """Get a per-thread read-only SQLite connection for cache lookups."""
        try:
            loc = getattr(self, "_cache_db_ro_local", None)
            if loc is None:
                loc = threading.local()
                self._cache_db_ro_local = loc
        except Exception:
            loc = None
        try:
            conn = getattr(loc, "conn", None) if loc is not None else None
        except Exception:
            conn = None
        if conn is not None:
            return conn
        self._ensure_phash_db()
        if getattr(self, "_phash_db", None) is None:
            return None
        try:
            conn = sqlite3.connect(self._phash_db_path, timeout=30, check_same_thread=False)
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA temp_store=MEMORY;")
            except Exception:
                pass
        except Exception:
            return None
        try:
            if loc is not None:
                loc.conn = conn
        except Exception:
            pass
        return conn
    
    def _close_phash_db(self):
        try:
            self._flush_cache_writes()
            with self._phash_db_lock:
                if self._phash_db is not None:
                    try:
                        self._phash_db.close()
                    except Exception:
                        pass
                    self._phash_db = None
        except Exception:
            pass

    def _enqueue_cache_write(self, item: Tuple):
        """Queue cache writes and flush them in batches to reduce SQLite commits."""
        should_flush = False
        with self._cache_write_lock:
            self._cache_write_queue.append(item)
            should_flush = len(self._cache_write_queue) >= self._cache_write_batch_size
        if should_flush:
            self._flush_cache_writes()

    def _flush_cache_writes(self):
        """Flush pending pHash/MD5 cache writes in one SQLite transaction."""
        with self._cache_write_lock:
            if not self._cache_write_queue:
                return
            batch = self._cache_write_queue
            self._cache_write_queue = []

        self._ensure_phash_db()
        if self._phash_db is None:
            return

        phash_rows = []
        md5_rows = []
        for item in batch:
            try:
                kind = item[0]
                if kind == "phash":
                    phash_rows.append(item[1:])
                elif kind == "md5":
                    md5_rows.append(item[1:])
            except Exception:
                continue

        with self._phash_db_lock:
            try:
                if phash_rows:
                    self._phash_db.executemany(
                        """
                        INSERT INTO phash_cache(path, size, mtime_ns, algo, hash, updated)
                        VALUES(?,?,?,?,?,?)
                        ON CONFLICT(path, algo) DO UPDATE SET
                          size=excluded.size,
                          mtime_ns=excluded.mtime_ns,
                          hash=excluded.hash,
                          updated=excluded.updated
                        """,
                        phash_rows,
                    )
                if md5_rows:
                    self._phash_db.executemany(
                        """
                        INSERT INTO md5_cache(path, size, mtime_ns, hash, updated)
                        VALUES(?,?,?,?,?)
                        ON CONFLICT(path) DO UPDATE SET
                          size=excluded.size,
                          mtime_ns=excluded.mtime_ns,
                          hash=excluded.hash,
                          updated=excluded.updated
                        """,
                        md5_rows,
                    )
                self._phash_db.commit()
            except Exception:
                try:
                    self._phash_db.rollback()
                except Exception:
                    pass
    
    def _phash_cache_get(self, file_path: str, size: int, mtime_ns: int, algo: str) -> Optional[str]:
        """Return cached hash string or None."""
        if not self.phash_cache_enabled:
            return None
        conn = self._get_cache_db_ro()
        if conn is None:
            return None
        try:
            p = os.path.abspath(file_path)
        except Exception:
            p = file_path
        try:
            # Query cache with path, algo, size, and mtime_ns to ensure exact match
            # This ensures we only return cached hash if file hasn't been modified
            row = conn.execute(
                "SELECT hash FROM phash_cache WHERE path=? AND algo=? AND size=? AND mtime_ns=?",
                (p, str(algo), int(size), int(mtime_ns)),
            ).fetchone()
            
        except Exception as e:
            # Log cache query errors for debugging (only in debug mode)
            if hasattr(self, '_debug_mode') and self._debug_mode:
                logger.debug(f"DEBUG: Cache query error for {os.path.basename(file_path)}: {e}")
            return None
        if not row:
            return None
        try:
            value = str(row[0])
            # Earlier versions could store a single hash under a multi-hash name (or the
            # reverse). Such a row skips the four-way vote, so calculate it again.
            parts = value.count('_') + 1
            if algo == "single_hash" and parts != 1:
                return None
            if algo == "multi_hash" and parts != 4:
                return None
            if algo == "video_multi_hash" and parts % 4:
                return None
            return value
        except Exception as e:
            # Log cache result parsing errors for debugging
            if hasattr(self, '_debug_mode') and self._debug_mode:
                logger.debug(f"DEBUG: Cache result parsing error for {os.path.basename(file_path)}: {e}")
            return None
    
    def _phash_cache_put(self, file_path: str, size: int, mtime_ns: int, algo: str, hash_str: str):
        if not self.phash_cache_enabled:
            return
        try:
            p = os.path.abspath(file_path)
        except Exception:
            p = file_path
        now = int(time.time())
        self._enqueue_cache_write(("phash", p, int(size), int(mtime_ns), str(algo), str(hash_str), now))
    
    def _md5_cache_get(self, file_path: str, size: int, mtime_ns: int) -> Optional[str]:
        """Return cached MD5 string or None."""
        if not self.md5_cache_enabled:
            return None
        conn = self._get_cache_db_ro()
        if conn is None:
            return None
        try:
            p = os.path.abspath(file_path)
        except Exception:
            p = file_path
        try:
            row = conn.execute(
                "SELECT size, mtime_ns, hash FROM md5_cache WHERE path=?",
                (p,),
            ).fetchone()
        except Exception:
            return None
        if not row:
            return None
        try:
            s0, m0, h0 = row
            if int(s0) == int(size) and int(m0) == int(mtime_ns):
                return str(h0)
        except Exception:
            return None
        return None
    
    def _md5_cache_put(self, file_path: str, size: int, mtime_ns: int, hash_str: str):
        if not self.md5_cache_enabled:
            return
        try:
            p = os.path.abspath(file_path)
        except Exception:
            p = file_path
        now = int(time.time())
        self._enqueue_cache_write(("md5", p, int(size), int(mtime_ns), str(hash_str), now))
    
    def is_image_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.IMAGE_EXTENSIONS
    
    def is_raw_image_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.RAW_EXTENSIONS

    def _get_image_pixel_dimensions(self, file_path: str) -> Tuple[int, int]:
        """Return display-oriented (width, height), reusing a previous read of this file."""
        stat_record = self.cached_file_stat(file_path)
        stamp = stat_record[1] if stat_record else None
        with self._file_stat_lock:
            cached = self._image_dimension_cache.get(file_path)
        if cached is not None and cached[0] == stamp:
            return cached[1], cached[2]
        width, height = self._read_image_pixel_dimensions(file_path)
        with self._file_stat_lock:
            self._image_dimension_cache[file_path] = (stamp, width, height)
        return width, height

    def _read_image_pixel_dimensions(self, file_path: str) -> Tuple[int, int]:
        """Return display-oriented (width, height), matching thumbnail metadata where possible."""
        if self.is_raw_image_file(file_path):
            try:
                import rawpy
                with rawpy.imread(file_path) as raw:
                    return int(raw.sizes.width), int(raw.sizes.height)
            except Exception:
                pass

        if not IMAGEHASH_AVAILABLE:
            return 0, 0

        try:
            with Image.open(file_path) as im:
                width, height = im.size
                orientation = 1
                try:
                    orientation = int(im.getexif().get(0x0112, 1) or 1)
                except Exception:
                    orientation = 1
                # Orientations 5–8 swap the axes. Reading the tag avoids decoding the pixels.
                if orientation in (5, 6, 7, 8):
                    width, height = height, width
                if width > 0 and height > 0:
                    return int(width), int(height)
        except Exception:
            pass
        return 0, 0

    def _build_image_quick_select_details(self, img_files: List[str]) -> List[dict]:
        """Collect resolution and file-size metadata for quick-select image strategies."""
        details: List[dict] = []
        for fp in img_files:
            try:
                stat_record = self.cached_file_stat(fp)
                if stat_record is None:
                    continue
                size_bytes, mtime = stat_record[0], stat_record[1]
                w, h = self._get_image_pixel_dimensions(fp)
                details.append({
                    "path": fp,
                    "resolution": int(w * h),
                    "width": int(w),
                    "height": int(h),
                    "size": size_bytes,
                    "mtime": mtime,
                })
            except Exception:
                continue
        return details

    def _apply_image_group_keep_decisions(
        self,
        decisions: Dict[str, bool],
        files: List[str],
        img_files: List[str],
        keep: str,
    ) -> None:
        """Mark every file except the keeper for deletion (including non-image sidecars)."""
        if keep not in files and img_files:
            keep = img_files[0]
        for fp in files:
            decisions[fp] = (fp != keep)
    
    def is_video_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.VIDEO_EXTENSIONS
    
    def is_audio_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.AUDIO_EXTENSIONS
    
    def is_pdf_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.PDF_EXTENSIONS
    
    def is_epub_file(self, file_path: str) -> bool:
        return os.path.splitext(file_path.lower())[1] in self.EPUB_EXTENSIONS
    
    def is_supported_file(self, file_path: str) -> bool:
        """Check if file extension is in the supported list."""
        ext = os.path.splitext(file_path.lower())[1]
        return ext in self.SUPPORTED_EXTENSIONS
    
    def _downsample_for_hash(self, img: Image.Image) -> None:
        """Decode at the hash edge so four algorithms share one reduced image."""
        try:
            edge = self.hash_image_size
            width, height = img.size
            if width > edge or height > edge:
                img.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            else:
                img.load()
        except Exception as resize_error:
            logger.debug("DEBUG: Hash downsample failed, using original: %s", resize_error)
            try:
                img.load()
            except Exception:
                pass

    def cached_file_stat(self, file_path: str) -> Optional[Tuple[int, float, float]]:
        """Return (size, modified time, created time), reading the disk only on the first request."""
        with self._file_stat_lock:
            cached = self._file_stat_cache.get(file_path)
        if cached is not None:
            return cached
        try:
            st = os.stat(file_path)
        except (OSError, TypeError, ValueError):
            return None
        created = getattr(st, "st_birthtime", None)
        if not created:
            # On Windows, st_ctime is the creation time.
            created = st.st_ctime
        record = (int(st.st_size), float(st.st_mtime), float(created))
        with self._file_stat_lock:
            self._file_stat_cache[file_path] = record
        return record

    def stats_are_cached(self, file_groups: Dict[str, List[str]]) -> bool:
        """True when every path already has a cached size and mtime."""
        with self._file_stat_lock:
            cache = self._file_stat_cache
            for files in file_groups.values():
                for file_path in files:
                    if file_path not in cache:
                        return False
        return True

    def dimensions_are_cached(self, paths: List[str]) -> bool:
        """True when pixel sizes for these paths are already known."""
        with self._file_stat_lock:
            for file_path in paths:
                stat_record = self._file_stat_cache.get(file_path)
                cached = self._image_dimension_cache.get(file_path)
                if stat_record is None or cached is None or cached[0] != stat_record[1]:
                    return False
        return True

    def forget_file_stats(self, paths: List[str]) -> None:
        """Drop cached size and dimensions for files that were removed."""
        with self._file_stat_lock:
            for file_path in paths:
                self._file_stat_cache.pop(file_path, None)
                self._image_dimension_cache.pop(file_path, None)

    def _calculate_single_hash(self, img: Image.Image) -> Optional[str]:
        """
        Calculate single perceptual hash using phash (perceptual hash) algorithm.
        phash is more accurate than average_hash and is a good balance between speed and accuracy.
        
        Pre-processing optimization:
        - Pre-resize large images to 256x256 before hash calculation
        - This improves accuracy by preserving more detail while keeping computation efficient
        - 256x256 matches multi-hash mode, allowing phash reuse between single and multi-hash modes
        
        Args:
            img: PIL Image object
            
        Returns:
            Hash string or None on error
        """
        try:
            if not IMAGEHASH_AVAILABLE:
                return None
            
            # Optimization: Check mode before converting (avoid unnecessary conversion)
            if img.mode != 'RGB':
                try:
                    img = img.convert('RGB')
                except Exception as convert_error:
                    logger.debug(f"DEBUG: Image mode conversion failed, using original mode: {convert_error}")
            
            # Pre-resize large images to improve accuracy
            # 256x256 matches multi-hash mode, allowing phash reuse between single and multi-hash modes
            # This helps phash capture more accurate frequency features during DCT
            # Optimization: Use BILINEAR instead of LANCZOS for faster resizing (2-3x faster, negligible accuracy impact for hash)
            try:
                w, h = img.size
                edge = self.hash_image_size
                if w > edge or h > edge:
                    # Resize to the hash edge (maintain aspect ratio)
                    # BILINEAR is faster than LANCZOS and sufficient for hash calculation
                    img.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            except Exception as resize_error:
                # If resize fails, continue with original image
                logger.debug(f"DEBUG: Image resize failed in single hash, using original: {resize_error}")
            
            # Use phash (perceptual hash) - more accurate than average_hash
            try:
                return str(imagehash.phash(img))
            except Exception as e:
                logger.debug(f"DEBUG: phash failed: {e}")
                # Fallback to average_hash if phash fails
                try:
                    return str(imagehash.average_hash(img))
                except Exception:
                    return None
        except Exception as e:
            logger.debug(f"DEBUG: Single hash calculation failed: {e}")
            return None
    
    def _calculate_multi_hash(self, img: Image.Image, cached_phash: Optional[str] = None) -> Optional[str]:
        """
        Calculate combined perceptual hash using multiple algorithms for better accuracy.
        Uses: average_hash, phash (perceptual), dhash (difference), and whash (wavelet).
        
        Optimizations:
        - Pre-resize large images to 256x256 before hash calculation for better accuracy
        - This improves hash quality by preserving more detail while keeping computation efficient
        - 256x256 is optimal for multi-hash: balances accuracy and performance for 4 algorithms
        - Reuse cached phash from single-hash mode if available (both use 256x256 now)
        - Convert to RGB once and reuse
        
        Args:
            img: PIL Image object
            cached_phash: Optional cached phash from single-hash mode to reuse
            
        Returns:
            Combined hash string in format: "avg_phash_diff_wave" or None on error
        """
        try:
            if not IMAGEHASH_AVAILABLE:
                return None
            
            # Optimization: Check mode before converting (avoid unnecessary conversion)
            if img.mode != 'RGB':
                try:
                    img = img.convert('RGB')
                except Exception as convert_error:
                    # If conversion fails, try to continue with original mode
                    logger.debug(f"DEBUG: Image mode conversion failed, using original mode: {convert_error}")
            
            # Pre-resize large images to improve accuracy for multi-hash calculation
            # 256x256 is optimal: provides better detail than 128x128 for multiple algorithms
            # while still being computationally efficient for parallel hash calculation
            # Optimization: Use BILINEAR instead of LANCZOS for faster resizing (2-3x faster, negligible accuracy impact)
            try:
                w, h = img.size
                edge = self.hash_image_size
                if w > edge or h > edge:
                    # Resize to the hash edge (maintain aspect ratio)
                    # BILINEAR is faster than LANCZOS and sufficient for hash calculation
                    img.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            except Exception as resize_error:
                # If resize fails, continue with original image
                logger.debug(f"DEBUG: Image resize failed in multi hash, using original: {resize_error}")
            
            # Optimization: Direct calculation instead of ThreadPoolExecutor for CPU-bound tasks
            # ThreadPoolExecutor overhead (thread creation, context switching) can be slower than direct calls
            # for CPU-intensive hash calculations. Direct calls are faster for small operations.
            hash_results = {}
            
            # Calculate all hashes directly (faster than ThreadPoolExecutor for CPU-bound tasks)
            try:
                hash_results['average'] = str(imagehash.average_hash(img))
            except Exception as e:
                logger.debug(f"DEBUG: average_hash failed: {e}")
                hash_results['average'] = None
            
            # Reuse cached phash if available (from single-hash mode, both use 256x256 now)
            if cached_phash:
                hash_results['perceptual'] = cached_phash
            else:
                try:
                    hash_results['perceptual'] = str(imagehash.phash(img))
                except Exception as e:
                    logger.debug(f"DEBUG: phash failed: {e}")
                    hash_results['perceptual'] = None
            
            try:
                hash_results['difference'] = str(imagehash.dhash(img))
            except Exception as e:
                logger.debug(f"DEBUG: dhash failed: {e}")
                hash_results['difference'] = None
            
            try:
                hash_results['wavelet'] = str(imagehash.whash(img))
            except Exception as e:
                logger.debug(f"DEBUG: whash failed: {e}")
                hash_results['wavelet'] = None
            
            # Combine available hashes (use placeholder for failed ones)
            hashes = [
                hash_results.get('average', ''),
                hash_results.get('perceptual', ''),
                hash_results.get('difference', ''),
                hash_results.get('wavelet', ''),
            ]
            
            # If at least one hash succeeded, return combined hash
            if any(hashes):
                # Return as string with separator for compatibility
                # Individual hashes will be compared using hamming distance in grouping phase
                combined_hash = "_".join(hashes)
                return combined_hash
            else:
                # All hashes failed
                return None
            
        except Exception as e:
            logger.debug(f"DEBUG: Multi-hash calculation failed: {e}")
            # Fallback to single hash if multi-hash fails
            try:
                return str(imagehash.average_hash(img))
            except Exception:
                return None
    
    def _prefetch_file_data(self, file_path: str) -> Optional[bytes]:
        """
        Pre-fetch file data to memory for faster I/O.
        Uses async I/O to read file while other operations are in progress.
        
        Args:
            file_path: Path to file to prefetch
            
        Returns:
            File data as bytes, or None if failed
        """
        if not self._file_prefetch_enabled:
            return None
        
        try:
            # Check cache first
            with self._file_prefetch_lock:
                if file_path in self._file_prefetch_cache:
                    data, _ = self._file_prefetch_cache[file_path]
                    return data
            
            # Check file size before reading (avoid reading huge files)
            try:
                file_size = os.path.getsize(file_path)
                # Only prefetch files smaller than 50MB to avoid memory issues
                if file_size > 50 * 1024 * 1024:
                    return None
            except Exception:
                return None
            
            # Read file data
            try:
                with open(file_path, 'rb') as f:
                    data = f.read()
                
                # Add to cache (with size limit)
                with self._file_prefetch_lock:
                    # Remove oldest entries if cache is too large
                    cache_size = sum(len(d) for d, _ in self._file_prefetch_cache.values())
                    while (len(self._file_prefetch_cache) >= self._file_prefetch_max_size or 
                           cache_size + len(data) > self._file_prefetch_max_bytes):
                        if not self._file_prefetch_cache:
                            break
                        # Remove oldest entry (FIFO)
                        oldest_key = next(iter(self._file_prefetch_cache))
                        old_data, _ = self._file_prefetch_cache.pop(oldest_key)
                        cache_size -= len(old_data)
                    
                    # Add new entry
                    self._file_prefetch_cache[file_path] = (data, time.time())
                
                return data
            except Exception as e:
                logger.debug(f"DEBUG: File prefetch failed for {os.path.basename(file_path)}: {e}")
                return None
        except Exception:
            return None
    
    def _prefetch_files_batch(self, file_paths: List[str], max_workers: int = 4):
        """
        Pre-fetch multiple files in parallel using async I/O.
        
        Args:
            file_paths: List of file paths to prefetch
            max_workers: Number of parallel prefetch workers
        """
        if not self._file_prefetch_enabled or not file_paths:
            return
        
        def prefetch_one(file_path: str):
            """Prefetch a single file."""
            try:
                self._prefetch_file_data(file_path)
            except Exception:
                pass  # Silently fail for prefetch
        
        # Prefetch in parallel; do not block on pool shutdown (with-block waits by default).
        prefetch_paths = file_paths[: self._file_prefetch_max_size * 2]
        if not prefetch_paths:
            return
        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            for fp in prefetch_paths:
                executor.submit(prefetch_one, fp)
        finally:
            executor.shutdown(wait=False)
    
    def _load_image_from_prefetch(self, file_path: str) -> Optional['Image.Image']:
        """
        Load image from prefetch cache if available, otherwise load normally.
        
        Args:
            file_path: Path to image file
            
        Returns:
            PIL Image object or None if failed
        """
        try:
            # Try to get from prefetch cache
            with self._file_prefetch_lock:
                if file_path in self._file_prefetch_cache:
                    data, _ = self._file_prefetch_cache[file_path]
                    # Load image from bytes
                    import io
                    try:
                        img = Image.open(io.BytesIO(data))
                        # Verify image is actually valid by trying to access size
                        _ = img.size
                        return img
                    except Exception:
                        # Invalid image data in cache, remove it
                        self._file_prefetch_cache.pop(file_path, None)
                        return None
        except Exception:
            pass
        
        # Fallback to normal file loading
        try:
            img = Image.open(file_path)
            # Verify image is actually valid by trying to access size
            _ = img.size
            return img
        except Exception:
            # Image cannot be identified or is corrupted - this is expected for some files
            return None
    
    def calculate_file_hash(self, file_path: str, multi: Optional[bool] = None) -> Optional[str]:
        """Calculate file hash (multi-algorithm pHash for images/videos if enabled, else MD5).

        ``multi`` overrides the scan's algorithm choice for this one call.
        """
        try:
            use_multi_hash = self.use_multi_hash if multi is None else multi
            if self.use_imagehash and IMAGEHASH_AVAILABLE:
                file_ext = os.path.splitext(file_path)[1].lower()
                common_image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
                is_raw_file = file_ext in self.RAW_EXTENSIONS
                is_video_file = file_ext in self.VIDEO_EXTENSIONS
                
                # Handle video files with perceptual hashing
                if is_video_file:
                    return self._calculate_video_perceptual_hash(file_path)
                
                if file_ext in common_image_extensions or is_raw_file:
                    try:
                        st = os.stat(file_path)
                        size = int(getattr(st, "st_size", 0) or 0)
                        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                    except Exception:
                        st = None
                        size = 0
                        mtime_ns = 0
                    
                    algo = "multi_hash" if use_multi_hash else "single_hash"  # Algorithm name based on mode
                    cached_phash = None  # For reusing phash from single-hash cache in multi-hash mode
                    
                    if st is not None:
                        try:
                            with self._phash_stats_lock:
                                self._phash_cache_lookups += 1
                        except Exception:
                            pass
                        
                        # First, try to get cached hash for current algorithm
                        cached = self._phash_cache_get(file_path, size, mtime_ns, algo)
                        if cached:
                            try:
                                with self._phash_stats_lock:
                                    self._phash_cache_hits += 1
                            except Exception:
                                pass
                            return f"img_{cached}"
                        
                        # If multi-hash mode and no multi-hash cache, try to reuse phash from single-hash cache
                        if use_multi_hash:
                            cached_single = self._phash_cache_get(file_path, size, mtime_ns, "single_hash")
                            if cached_single:
                                # Reuse the phash from single-hash cache (both use 256x256 now)
                                cached_phash = cached_single
                                try:
                                    with self._phash_stats_lock:
                                        self._phash_cache_hits += 1  # Count as cache hit for phash reuse
                                except Exception:
                                    pass
                        
                        if not cached and not cached_phash:
                            try:
                                with self._phash_stats_lock:
                                    self._phash_cache_misses += 1
                            except Exception:
                                pass
                            # Debug: Log cache miss for multi_hash to help diagnose
                            if use_multi_hash and self._phash_cache_misses % 100 == 0:
                                logger.debug(f"DEBUG: Cache miss for multi_hash: {os.path.basename(file_path)} (algo={algo}, size={size}, mtime_ns={mtime_ns})")
                    
                    try:
                        img = None
                        if is_raw_file:
                            # Handle RAW files using rawpy
                            try:
                                import rawpy
                                with rawpy.imread(file_path) as raw:
                                    try:
                                        # Try to extract embedded thumbnail first (fast)
                                        thumb = raw.extract_thumb()
                                        if thumb.format == rawpy.ThumbFormat.JPEG:
                                            import io
                                            img = Image.open(io.BytesIO(thumb.data))
                                        else:
                                            # Bitmap thumbnail
                                            img = Image.fromarray(thumb.data)
                                    except Exception:
                                        # Fallback to full postprocess (slower but more accurate)
                                        rgb = raw.postprocess(
                                            use_camera_wb=True,
                                            no_auto_bright=True,
                                            bright=1.0,
                                            half_size=True  # Use half size for faster processing
                                        )
                                        img = Image.fromarray(rgb)
                            except ImportError:
                                # rawpy not available, fall back to MD5
                                pass
                            except Exception as raw_error:
                                # RAW processing failed, fall back to MD5
                                # Only log if it's not a common "unsupported format" error
                                # rawpy errors can be bytes or strings
                                error_str = ""
                                if isinstance(raw_error, bytes):
                                    try:
                                        # Decode bytes to get actual error message
                                        error_str = raw_error.decode('utf-8', errors='ignore')
                                    except Exception:
                                        error_str = str(raw_error)
                                else:
                                    error_str = str(raw_error)
                                
                                # Silently ignore common "unsupported format" errors
                                # Check the decoded/string error message (case-insensitive)
                                error_lower = error_str.lower()
                                if ('unsupported file format' not in error_lower and 
                                    'not raw file' not in error_lower):
                                    # Only log unexpected errors
                                    logger.debug(f"DEBUG: RAW file processing failed for {os.path.basename(file_path)}: {raw_error}")
                                # Silently fall back to MD5 for unsupported formats
                                pass
                        else:
                            # Handle common image formats
                            # ImageFile.LOAD_TRUNCATED_IMAGES is already set to True at module level
                            # This allows loading truncated images (common with some JPEG files)
                            try:
                                # Try to load from prefetch cache first (faster I/O)
                                img = self._load_image_from_prefetch(file_path)
                                if img is None:
                                    # Fallback to normal file loading
                                    try:
                                        img = Image.open(file_path)
                                        # Verify image is valid
                                        _ = img.size
                                    except Exception:
                                        # Image cannot be identified or is corrupted
                                        # This is expected for some files, silently fall back to MD5
                                        img = None
                                
                                if img is not None:
                                    # One decode shared by every hash. Pillow's thumbnail
                                    # reads a reduced JPEG instead of the full frame.
                                    self._downsample_for_hash(img)
                            except Exception as img_open_error:
                                # If loading fails, try opening without load() call
                                # Some truncated images can still be processed
                                try:
                                    img = Image.open(file_path)
                                    # Verify image is valid
                                    _ = img.size
                                    self._downsample_for_hash(img)
                                except Exception:
                                    # Image cannot be opened or identified - this is expected for corrupted files
                                    # Silently fall back to MD5 without logging (reduces noise)
                                    img = None
                        
                        if img is not None:
                            # RAW frames skip the JPEG path above, so limit them here too.
                            # A second call is a no-op once the image is already within the edge.
                            self._downsample_for_hash(img)
                            # Use single or multi-hash algorithm based on setting
                            if use_multi_hash:
                                # Pass cached phash to reuse from single-hash mode
                                img_hash = self._calculate_multi_hash(img, cached_phash=cached_phash)
                            else:
                                img_hash = self._calculate_single_hash(img)
                            img.close()  # Explicitly close to free memory
                            
                            if st is not None and img_hash:
                                self._phash_cache_put(file_path, size, mtime_ns, algo, img_hash)
                                try:
                                    with self._phash_stats_lock:
                                        self._phash_cache_puts += 1
                                except Exception:
                                    pass
                            return f"img_{img_hash}" if img_hash else None
                        else:
                            # Image could not be loaded (corrupted or unsupported format)
                            # Silently fall back to MD5 - this is expected for some files
                            pass
                    except Exception as img_error:
                        # Image processing failed, fall back to MD5
                        # Only log unexpected errors (not common "cannot identify" errors)
                        error_str = str(img_error)
                        if 'cannot identify' not in error_str.lower() and 'unsupported' not in error_str.lower():
                            logger.debug(f"DEBUG: Image hash calculation failed for {os.path.basename(file_path)}: {img_error}")
                        pass
            
            return self.calculate_file_hash_cpu(file_path)
        except Exception as e:
            logger.debug(f"DEBUG: calculate_file_hash error {file_path}: {e}")
            return None

    def calculate_phash_only(self, file_path: str) -> Optional[str]:
        """Compute phash (single_hash algo) for tier-1 duplicate screening.

        Runs on many threads, so it must not touch self.use_multi_hash. Toggling that
        flag here left it off for the rest of the scan and cached one-hash values as
        four-hash ones.
        """
        result = self.calculate_file_hash(file_path, multi=False)
        return result[4:] if result and result.startswith('img_') else None

    def _find_phash_candidate_files(
        self,
        image_files: List[str],
        phase_num: int,
        total_phases: int,
    ) -> Set[str]:
        """
        Tier-1 screening: compute phash for all images, return only files that
        might have duplicates (exact or LSH-similar phash). Skips unique images.
        """
        if not image_files or not IMAGEHASH_AVAILABLE:
            return set(image_files)

        phash_to_files: Dict[str, List[str]] = defaultdict(list)
        failed_files: List[str] = []
        total = len(image_files)
        processed = 0

        max_workers = self.hash_workers
        max_inflight = max(max_workers * 6, 64)
        last_update_time = time.time()
        phash_progress_end = 0.72

        def report_tier(phase_progress: float, detail: str, *, force: bool = False) -> None:
            self._report_scan_progress(
                phase_num,
                total_phases,
                phase_progress,
                detail,
                force=force,
            )

        report_tier(0.0, f"Fingerprinting photos 0/{total:,}", force=True)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            file_iter = iter(image_files)
            inflight: Dict = {}

            def submit_one() -> bool:
                try:
                    fp = next(file_iter)
                except StopIteration:
                    return False
                if self.scan_cancelled:
                    return False
                inflight[executor.submit(self.calculate_phash_only, fp)] = fp
                return True

            for _ in range(min(max_inflight, total)):
                if not submit_one():
                    break

            while inflight:
                if self.scan_cancelled:
                    try:
                        executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    return set(image_files)

                done, _pending = wait(frozenset(inflight.keys()), timeout=0.25, return_when=FIRST_COMPLETED)
                if not done:
                    continue

                for fut in done:
                    fp = inflight.pop(fut, None)
                    try:
                        ph = fut.result()
                        if ph:
                            phash_to_files[ph].append(fp)
                        else:
                            failed_files.append(fp)
                    except Exception:
                        failed_files.append(fp)

                    processed += 1
                    current_time = time.time()
                    if (
                        processed % 50 == 0
                        or processed == total
                        or (current_time - last_update_time) >= 0.25
                    ):
                        phase_progress = phash_progress_end * (processed / total if total > 0 else 0.0)
                        report_tier(
                            phase_progress,
                            f"Fingerprinting photos {processed:,}/{total:,}",
                        )
                        last_update_time = current_time

                    while len(inflight) < max_inflight and submit_one():
                        pass

        candidates: Set[str] = set(failed_files)

        for _ph, files in phash_to_files.items():
            if len(files) > 1:
                candidates.update(files)

        # Include hashes that already have several files: a lone photo can still be a
        # near-duplicate of a pair that shares one hash.
        report_tier(
            phash_progress_end,
            f"Comparing {len(phash_to_files):,} photo fingerprints...",
            force=True,
        )
        values = {ph: hash_to_int(ph) for ph in phash_to_files}
        for ph, value in values.items():
            if value is None:
                candidates.update(phash_to_files[ph])
        values = {ph: value for ph, value in values.items() if value is not None}
        for index, (first, second) in enumerate(
            candidate_hash_pairs(values, self.hamming_threshold * 2, lambda: self.scan_cancelled)
        ):
            if index % 1000 == 0 and self.scan_cancelled:
                return set(image_files)
            candidates.update(phash_to_files[first])
            candidates.update(phash_to_files[second])

        skipped = total - len(candidates)
        report_tier(
            1.0,
            f"Found {len(candidates):,} photos with a possible match",
            force=True,
        )
        logger.debug(
            "DEBUG: Tier-1 phash screening: %d candidates, %d skipped (unique phash)",
            len(candidates),
            skipped,
        )
        return candidates
    
    def _calculate_video_perceptual_hash(self, file_path: str) -> Optional[str]:
        """Calculate perceptual hash for video files by extracting keyframes."""
        try:
            # Check cache first
            try:
                st = os.stat(file_path)
                size = int(getattr(st, "st_size", 0) or 0)
                mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
            except Exception:
                st = None
                size = 0
                mtime_ns = 0
            
            algo = "video_multi_hash" if self.use_multi_hash else "video_single_hash"  # Algorithm name based on mode
            if st is not None:
                try:
                    with self._phash_stats_lock:
                        self._phash_cache_lookups += 1
                except Exception:
                    pass
                cached = self._phash_cache_get(file_path, size, mtime_ns, algo)
                if cached:
                    try:
                        with self._phash_stats_lock:
                            self._phash_cache_hits += 1
                    except Exception:
                        pass
                    return f"vid_{cached}"
                else:
                    try:
                        with self._phash_stats_lock:
                            self._phash_cache_misses += 1
                    except Exception:
                        pass
            
            # Try to import OpenCV for video processing
            try:
                import cv2
            except ImportError:
                # OpenCV not available, fall back to MD5
                logger.debug(f"DEBUG: OpenCV not available for video hash, falling back to MD5 for {os.path.basename(file_path)}")
                # Return None to trigger MD5 fallback in calculate_file_hash
                return None
            
            # Extract keyframes from video
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                cap.release()
                return None
            
            try:
                # Get video properties
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                if fps <= 0 or frame_count <= 0:
                    cap.release()
                    return None
                
                duration = frame_count / fps
                
                # Extract frames at multiple time points for better accuracy
                # Sample at: start (0%), 25%, 50%, 75%, and end (100%)
                time_points = [0.0, 0.25, 0.5, 0.75, 1.0]
                frame_hashes = []
                
                for time_ratio in time_points:
                    # Calculate frame number
                    target_frame = int(frame_count * time_ratio)
                    # Clamp to valid range
                    target_frame = max(0, min(target_frame, frame_count - 1))
                    
                    # Seek to target frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    
                    if ret and frame is not None:
                        try:
                            # Convert BGR to RGB
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            # Resize frame to reduce processing time (max 512px width)
                            height, width = frame_rgb.shape[:2]
                            if width > 512:
                                scale = 512 / width
                                new_width = 512
                                new_height = int(height * scale)
                                frame_rgb = cv2.resize(frame_rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)
                            
                            # Convert to PIL Image and calculate multi-hash
                            img = Image.fromarray(frame_rgb)
                            # Use multi-hash algorithm for each frame
                            if self.use_multi_hash:
                                frame_hash = self._calculate_multi_hash(img)
                            else:
                                frame_hash = self._calculate_single_hash(img)
                            if frame_hash:
                                frame_hashes.append(frame_hash)
                            img.close()
                        except Exception as frame_error:
                            logger.debug(f"DEBUG: Failed to process frame at {time_ratio*100}% for {file_path}: {frame_error}")
                            continue
                
                cap.release()
                
                if not frame_hashes:
                    # No frames extracted, fall back to MD5
                    return None
                
                # Combine frame hashes into a single video hash
                # Each frame hash is already a multi-hash, so we combine them with separator
                video_hash = "_".join(frame_hashes)
                
                # Cache the result
                if st is not None and video_hash:
                    self._phash_cache_put(file_path, size, mtime_ns, algo, video_hash)
                    try:
                        with self._phash_stats_lock:
                            self._phash_cache_puts += 1
                    except Exception:
                        pass
                
                return f"vid_{video_hash}"
                
            except Exception as video_error:
                cap.release()
                logger.debug(f"DEBUG: Video hash calculation failed for {file_path}: {video_error}")
                return None
                
        except Exception as e:
            logger.debug(f"DEBUG: _calculate_video_perceptual_hash error for {file_path}: {e}")
            return None
    
    def calculate_file_hash_cpu(self, file_path: str) -> Optional[str]:
        """Calculate MD5 hash using CPU."""
        try:
            st = os.stat(file_path)
            file_size = int(getattr(st, "st_size", 0) or 0)
            try:
                mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
            except Exception:
                mtime_ns = int(getattr(st, "st_mtime", 0.0) * 1e9)
            
            if self.md5_cache_enabled:
                try:
                    with self._phash_stats_lock:
                        self._md5_cache_lookups += 1
                except Exception:
                    pass
                try:
                    cached = self._md5_cache_get(file_path, file_size, mtime_ns)
                    if cached:
                        with self._phash_stats_lock:
                            self._md5_cache_hits += 1
                        return cached
                    else:
                        with self._phash_stats_lock:
                            self._md5_cache_misses += 1
                except Exception:
                    pass
            
            md5_hash = hashlib.md5()
            
            # Adaptive strategy: preload small files to RAM for speed, chunk large files for memory efficiency
            # Threshold: 10MB - files smaller than this are preloaded, larger files are chunked
            PRELOAD_THRESHOLD = 10 * 1024 * 1024  # 10MB
            
            if file_size <= PRELOAD_THRESHOLD:
                # Preload small files to RAM for faster I/O
                with open(file_path, "rb") as f:
                    data = f.read()
                    md5_hash.update(data)
            else:
                # Chunk large files to avoid memory issues
                chunk_size = 262144 if file_size > 100 * 1024 * 1024 else 131072
                with open(file_path, "rb") as f:
                    for byte_block in iter(lambda: f.read(chunk_size), b""):
                        md5_hash.update(byte_block)
            
            digest = md5_hash.hexdigest()
            
            if digest and self.md5_cache_enabled:
                self._md5_cache_put(file_path, file_size, mtime_ns, digest)
                with self._phash_stats_lock:
                    self._md5_cache_puts += 1
            return digest
        except Exception as e:
            logger.debug(f"DEBUG: calculate_file_hash_cpu error {file_path}: {e}")
            return None
    
    def calculate_partial_hash(
        self,
        file_path: str,
        chunk_size: int = 4096,
        file_size: Optional[int] = None,
        mtime_ns: Optional[int] = None,
    ) -> Optional[str]:
        """Calculate partial MD5 hash (Start + Middle + End) with caching.
        
        The partial hash is cached to avoid recalculating on every scan.
        Uses a special cache key format: "partial_{hash}" in MD5 cache.
        
        Args:
            file_path: Path to the file
            chunk_size: Bytes to read from start/middle/end
            file_size: Pre-known file size (avoids redundant os.stat)
            mtime_ns: Pre-known mtime in nanoseconds (avoids redundant os.stat)
        """
        try:
            if file_size is None or mtime_ns is None:
                st = os.stat(file_path)
                file_size = int(getattr(st, "st_size", 0) or 0)
                try:
                    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                except Exception:
                    mtime_ns = int(getattr(st, "st_mtime", 0.0) * 1e9)
            if file_size <= 0:
                return None
            
            # Check cache first (reuse MD5 cache infrastructure with special marker)
            # We use a virtual path with "partial_" prefix to distinguish from full MD5
            if self.md5_cache_enabled:
                try:
                    with self._phash_stats_lock:
                        self._md5_cache_lookups += 1
                except Exception:
                    pass
                try:
                    # Use a special cache key for partial hash
                    cache_path = f"partial_{os.path.abspath(file_path)}"
                    cached = self._md5_cache_get(cache_path, file_size, mtime_ns)
                    if cached:
                        with self._phash_stats_lock:
                            self._md5_cache_hits += 1
                        return cached
                    else:
                        with self._phash_stats_lock:
                            self._md5_cache_misses += 1
                except Exception:
                    pass
            
            # Calculate partial hash
            with open(file_path, 'rb') as f:
                data = f.read(chunk_size)
                if not data:
                    return None
                if file_size > chunk_size * 3:
                    f.seek(file_size // 2)
                    data += f.read(chunk_size)
                    f.seek(-chunk_size, 2)
                    data += f.read(chunk_size)
                partial_hash = hashlib.md5(data).hexdigest()
            
            # Cache the partial hash result
            if self.md5_cache_enabled and partial_hash:
                try:
                    cache_path = f"partial_{os.path.abspath(file_path)}"
                    self._md5_cache_put(cache_path, file_size, mtime_ns, partial_hash)
                    with self._phash_stats_lock:
                        self._md5_cache_puts += 1
                except Exception:
                    pass
            
            return partial_hash
        except Exception:
            return None
    
    def collect_files_by_size(
        self,
        path: str,
        size_groups: Dict[int, List[str]],
        total_collected: List[int],
        size_groups_lock: threading.Lock,
        total_collected_lock: threading.Lock,
        total_image_files: List[int],
        total_image_files_lock: threading.Lock,
        all_image_files: Optional[List[str]] = None,
        all_image_files_lock: Optional[threading.Lock] = None,
        file_metadata: Optional[Dict[str, Tuple[int, float]]] = None,
        file_metadata_lock: Optional[threading.Lock] = None,
    ):
        """Collect files and group by size (optimized with os.scandir)."""
        try:
            update_counter = 0
            local_size_groups = defaultdict(list)
            local_count = 0
            local_image_count = 0
            local_all_images = []
            local_file_metadata = {}
            
            stack = [path]
            system_dirs_lower = self._get_system_dirs()
            
            while stack:
                if self.scan_cancelled:
                    return
                
                current_path = stack.pop()
                
                try:
                    with os.scandir(current_path) as it:
                        for entry in it:
                            if self.scan_cancelled:
                                return
                            
                            try:
                                name_lower = entry.name.lower()
                                
                                if entry.is_dir(follow_symlinks=False):
                                    if name_lower not in system_dirs_lower:
                                        stack.append(entry.path)
                                        
                                elif entry.is_file(follow_symlinks=False):
                                    if entry.name.startswith('._'):
                                        continue
                                    
                                    # Only process supported file types (images, videos, audio, PDFs, EPUBs)
                                    if not self.is_supported_file(entry.name):
                                        continue
                                    
                                    stat_info = entry.stat(follow_symlinks=False)
                                    file_size = stat_info.st_size
                                    
                                    if file_size > 0:
                                        local_size_groups[file_size].append(entry.path)
                                        local_file_metadata[entry.path] = (file_size, stat_info.st_mtime)
                                        local_count += 1
                                        
                                        if self.is_image_file(entry.name):
                                            local_image_count += 1
                                            if all_image_files is not None:
                                                local_all_images.append(entry.path)
                                        
                                        update_counter += 1
                                        
                                        if update_counter >= 5000:
                                            with size_groups_lock:
                                                for size, paths in local_size_groups.items():
                                                    size_groups[size].extend(paths)
                                                local_size_groups.clear()
                                            
                                            with total_collected_lock:
                                                total_collected[0] += local_count
                                                local_count = 0
                                            
                                            with total_image_files_lock:
                                                total_image_files[0] += local_image_count
                                                local_image_count = 0
                                            
                                            if all_image_files is not None and all_image_files_lock is not None and local_all_images:
                                                with all_image_files_lock:
                                                    all_image_files.extend(local_all_images)
                                                local_all_images = []
                                            
                                            if file_metadata is not None and file_metadata_lock is not None and local_file_metadata:
                                                with file_metadata_lock:
                                                    file_metadata.update(local_file_metadata)
                                                local_file_metadata = {}
                                            
                                            update_counter = 0
                            except (OSError, PermissionError):
                                continue
                except (OSError, PermissionError):
                    continue
            
            if local_size_groups:
                with size_groups_lock:
                    for size, paths in local_size_groups.items():
                        size_groups[size].extend(paths)
            
            if all_image_files is not None and all_image_files_lock is not None and local_all_images:
                with all_image_files_lock:
                    all_image_files.extend(local_all_images)
            
            if file_metadata is not None and file_metadata_lock is not None and local_file_metadata:
                with file_metadata_lock:
                    file_metadata.update(local_file_metadata)
            
            with total_collected_lock:
                total_collected[0] += local_count
            
            with total_image_files_lock:
                total_image_files[0] += local_image_count
        except Exception as e:
            logger.debug(f"collect_files_by_size error: {e}")
    
    def perform_partial_hashing(self, file_paths: List[str], phase_num: int = None, total_phases: int = None) -> Dict[str, List[str]]:
        """Perform partial hashing for fast pre-filtering.
        
        Args:
            file_paths: List of file paths to process
            phase_num: Phase number for status display (if None, will be determined from use_imagehash)
            total_phases: Total number of phases for status display (if None, will be determined from use_imagehash)
        """
        partial_groups = defaultdict(list)
        failed_count = 0
        total = len(file_paths)
        processed = 0
        
        # Determine phase info if not provided
        if phase_num is None or total_phases is None:
            if self.use_imagehash:
                phase_num = 2
                total_phases = 3
            else:
                phase_num = 3
                total_phases = 4
        
        def _partial_key(fp: str) -> Optional[str]:
            try:
                st = os.stat(fp)
                size = int(getattr(st, "st_size", 0) or 0)
                if size <= 0:
                    return None
                try:
                    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                except Exception:
                    mtime_ns = int(getattr(st, "st_mtime", 0.0) * 1e9)
                ph = self.calculate_partial_hash(fp, file_size=size, mtime_ns=mtime_ns)
                if not ph:
                    return None
                return f"{size}_{ph}"
            except Exception:
                return None
        
        # Partial hashing is I/O-intensive, use more workers
        max_workers = max(4, int(self.hash_workers * 1.5))  # Use hash_workers as base
        max_inflight = max(64, max_workers * 8)  # Increase inflight tasks for better parallelism
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            it = iter(file_paths)
            inflight = {}
            
            def submit_one():
                try:
                    fp = next(it)
                except StopIteration:
                    return False
                if self.scan_cancelled:
                    return False
                fut = executor.submit(_partial_key, fp)
                inflight[fut] = fp
                return True
            
            for _ in range(min(max_inflight, total if total else max_inflight)):
                if not submit_one():
                    break
            
            # Optimized progress update interval (aligned with full hash calculation):
            # - For small batches (< 100 files): update every file (real-time)
            # - For medium batches (100-1000 files): update every 10 files
            # - For large batches (> 1000 files): update every 1% or every 50 files, whichever is more frequent
            if total < 100:
                progress_update_interval = 1  # Every file for small batches
            elif total < 1000:
                progress_update_interval = 10  # Every 10 files for medium batches
            else:
                # For large batches, update every 1% or every 50 files (whichever is smaller)
                progress_update_interval = min(max(1, total // 100), 50)
            
            # Time-based throttling: update at most once per 100ms to avoid UI overload
            last_update_time = time.time()
            min_update_interval = 0.1  # 100ms minimum between updates
            last_ui = 0
            
            while inflight:
                if self.scan_cancelled:
                    try:
                        executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    return partial_groups
                
                wait_set = frozenset(inflight.keys())
                done, _pending = wait(wait_set, timeout=0.25, return_when=FIRST_COMPLETED)
                if not done:
                    continue
                
                for fut in done:
                    fp = inflight.pop(fut, None)
                    try:
                        key = fut.result()
                        if key:
                            partial_groups[key].append(fp)
                        else:
                            failed_count += 1
                    except Exception:
                        failed_count += 1
                    
                    processed += 1
                    
                    # Update progress with throttling (aligned with full hash calculation logic)
                    current_time = time.time()
                    should_update = (
                        processed % progress_update_interval == 0 or 
                        processed == total or
                        (current_time - last_update_time) >= min_update_interval
                    )
                    
                    if should_update:
                        # Calculate phase progress (0.0-1.0) for current phase only
                        phase_progress = processed / total if total > 0 else 0.0
                        # Pass phase progress (0.0-1.0) instead of overall progress
                        self.progress_callback(phase_progress)
                        self.status_callback(f"{phase_num}/{total_phases} Scanning: Checking file contents {processed:,}/{total:,}")
                        last_update_time = current_time
                        last_ui = processed
                    
                    while len(inflight) < max_inflight and submit_one():
                        pass
        
        return partial_groups

    def _parse_multi_hash_parts(self, hash_val: str) -> Optional[Tuple[str, str, str, str]]:
        """Return the four perceptual-hash components stored on an image hash.

        Scan results are prefixed with ``img_``, so a multi-hash looks like
        ``img_{avg}_{phash}_{dhash}_{whash}`` (five segments). Comparing on a
        raw four-way split never matched that form, and similarity voting
        never ran.
        """
        if not hash_val or not isinstance(hash_val, str):
            return None
        body = hash_val[4:] if hash_val.startswith('img_') else hash_val
        parts = body.split('_')
        if len(parts) != 4:
            return None
        return parts[0], parts[1], parts[2], parts[3]

    def _photo_stem(self, file_path: str) -> str:
        """Basename without extension or a trailing copy marker."""
        stem = os.path.splitext(os.path.basename(file_path))[0]
        stem = _COPY_SUFFIX_RE.sub('', stem).strip()
        return stem.lower()

    def _cluster_by_partial_hash(self, files: List[str]) -> List[List[str]]:
        """Split files into clusters that share a start/middle/end fingerprint."""
        clusters: Dict[str, List[str]] = defaultdict(list)
        for file_path in files:
            partial = self.calculate_partial_hash(file_path)
            if partial:
                clusters[partial].append(file_path)
        return [group for group in clusters.values() if len(group) > 1]

    def _pair_is_similar(
        self,
        hash1: str,
        hash2: str,
        parsed_image_objs: Dict,
        hash_to_files: Dict[str, List[str]],
        skip_orb_verification: bool,
    ) -> bool:
        """True when enough perceptual algorithms agree, and verification passes."""
        objs1 = parsed_image_objs.get(hash1)
        objs2 = parsed_image_objs.get(hash2)
        if not objs1 or not objs2:
            return False

        agreements = 0
        threshold = self.hamming_threshold
        for hash_a, hash_b in zip(objs1, objs2):
            if hash_a is None or hash_b is None:
                continue
            try:
                if hamming(hash_a, hash_b) <= threshold:
                    agreements += 1
            except Exception:
                continue
        if agreements < self.min_agreement:
            return False

        should_verify = (
            self.opencv_verification_method
            and not skip_orb_verification
            and not self.defer_orb_verification
        )
        if not should_verify:
            return True
        files1 = hash_to_files.get(hash1, [])
        files2 = hash_to_files.get(hash2, [])
        return bool(self._verify_similarity_opencv(
            hash1, hash2, files1, files2, method=self.opencv_verification_method
        ))

    def _assemble_similarity_groups(
        self,
        similarity_pairs: List[Tuple[str, str]],
        hash_to_files: Dict[str, List[str]],
        parsed_image_objs: Dict,
        skip_orb_verification: bool,
    ) -> Tuple[Dict[str, List[str]], Set[str]]:
        """Cluster agreed pairs. Every member has to match its group's reference."""
        hash_uf = UnionFind()
        links: Dict[str, Set[str]] = defaultdict(set)
        for hash1, hash2 in similarity_pairs:
            hash_uf.union(hash1, hash2)
            links[hash1].add(hash2)
            links[hash2].add(hash1)

        def linked(reference: str, other: str) -> bool:
            # The pHash pre-filter allows a different pHash, so check unlinked members too.
            return other in links[reference] or self._pair_is_similar(
                reference, other, parsed_image_objs, hash_to_files, skip_orb_verification
            )

        duplicate_groups: Dict[str, List[str]] = {}
        processed: Set[str] = set()
        for members in hash_uf.groups().values():
            # Best-connected hash first: it keeps the most copies together.
            members.sort(key=lambda item: (-len(links[item]), item))
            for cluster in star_clusters(members, linked):
                files = list(dict.fromkeys(
                    path for hash_val in cluster for path in hash_to_files.get(hash_val, [])
                ))
                if len(cluster) > 1 and len(files) > 1:
                    duplicate_groups[min(cluster)] = files
                    processed.update(cluster)
        return duplicate_groups, processed

    def _group_by_similarity_single_hash(self, hash_groups: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """Group exact hashes, and single perceptual hashes within the Hamming threshold."""
        duplicate_groups: Dict[str, List[str]] = {}
        phash_to_files: Dict[str, List[str]] = defaultdict(list)

        for hash_val, files in hash_groups.items():
            unique_files = list(dict.fromkeys(files))
            body = ''
            if isinstance(hash_val, str) and hash_val.startswith('img_'):
                body = hash_val[4:]
            if body and '_' not in body:
                phash_to_files[body].extend(unique_files)
            elif len(unique_files) > 1:
                duplicate_groups[hash_val] = unique_files

        values = {ph: hash_to_int(ph) for ph in phash_to_files}
        values = {ph: value for ph, value in values.items() if value is not None}
        threshold = self.hamming_threshold
        uf = UnionFind()
        degree: Dict[str, int] = defaultdict(int)
        for ph in phash_to_files:
            uf.find(ph)
        for first, second in candidate_hash_pairs(values, threshold, lambda: self.scan_cancelled):
            uf.union(first, second)
            degree[first] += 1
            degree[second] += 1

        for members in uf.groups().values():
            members.sort(key=lambda item: (-degree[item], item))
            for cluster in star_clusters(
                members, lambda a, b: hamming(values[a], values[b]) <= threshold
            ):
                files = list(dict.fromkeys(path for ph in cluster for path in phash_to_files[ph]))
                if len(files) > 1:
                    duplicate_groups[f"img_{min(cluster)}"] = files
        return duplicate_groups

    def _group_by_similarity_multi_hash(self, hash_groups: Dict[str, List[str]], skip_orb_verification: bool = False) -> Dict[str, List[str]]:
        """
        Group files by multi-algorithm hash similarity using hamming distance.
        
        Uses a voting mechanism: requires at least 3 out of 4 algorithms to agree
        that images are similar (hamming distance <= threshold).
        
        This reduces false positives compared to exact match while maintaining
        good accuracy for true duplicates.
        
        Args:
            hash_groups: Dict mapping hash strings to file lists
            skip_orb_verification: If True, skip ORB verification (will be done in separate phase)
            
        Returns:
            Dict mapping group IDs to file lists (duplicate groups)
        """
        if not IMAGEHASH_AVAILABLE:
            # Fallback to exact match if imagehash not available
            duplicate_groups = {}
            for hash_val, files in hash_groups.items():
                if len(files) > 1:
                    unique_files = list(dict.fromkeys(files))
                    if len(unique_files) > 1:
                        duplicate_groups[hash_val] = unique_files
            return duplicate_groups
        
        # Perceptual multi-hashes go through voting. Everything else (MD5, video
        # composites, single-hash fallbacks) is an exact match only — dropping
        # those keys used to hide document and audio duplicates in image modes.
        hash_to_files = {}
        exact_plain_groups = {}
        for hash_val, files in hash_groups.items():
            unique_files = list(dict.fromkeys(files))
            if self._parse_multi_hash_parts(hash_val):
                hash_to_files[hash_val] = unique_files
            elif len(unique_files) > 1:
                exact_plain_groups[hash_val] = unique_files

        if not hash_to_files:
            return exact_plain_groups
        
        parsed = {
            hash_val: tuple(hash_to_int(part) for part in self._parse_multi_hash_parts(hash_val))
            for hash_val in hash_to_files
        }

        # The perceptual hash picks candidates, then all four algorithms vote.
        # Hashes that several files already share take part too. Leaving them out
        # split one photo into a full-size pair and a separate resized pair.
        phash_values = {key: parts[1] for key, parts in parsed.items() if parts[1] is not None}
        similarity_pairs = []
        last_update = time.time()
        for index, (hash1, hash2) in enumerate(
            candidate_hash_pairs(phash_values, self.hamming_threshold * 2, lambda: self.scan_cancelled), 1
        ):
            if self.scan_cancelled:
                break
            if self._pair_is_similar(hash1, hash2, parsed, hash_to_files, skip_orb_verification):
                similarity_pairs.append((hash1, hash2))
            if index % 1000 == 0 and time.time() - last_update >= 0.5:
                last_update = time.time()
                self.status_callback(f"Comparing similar photos ({index:,} pairs)...")

        duplicate_groups, grouped = self._assemble_similarity_groups(
            similarity_pairs, hash_to_files, parsed, skip_orb_verification
        )
        verify_inline = self.opencv_verification_method and not skip_orb_verification
        for hash_val, files in hash_to_files.items():
            if hash_val in grouped or len(files) < 2:
                continue
            if not verify_inline:
                duplicate_groups[hash_val] = files
                continue
            clusters = star_clusters(files, lambda a, b: self._verify_similarity_opencv(
                hash_val, hash_val, [a], [b], method=self.opencv_verification_method
            ))
            for number, cluster in enumerate(clusters):
                if len(cluster) > 1:
                    duplicate_groups[f"{hash_val}_subgroup_{number}"] = cluster
        duplicate_groups.update(exact_plain_groups)
        return duplicate_groups

    def _visual_signature(self, file_path: str) -> Optional['np.ndarray']:
        """64x64 colour miniature used to confirm that two pictures look the same."""
        record = self.cached_file_stat(file_path)
        key = (file_path, record[:2] if record else None)
        with self._visual_cache_lock:
            if key in self._visual_cache:
                return self._visual_cache[key]
        signature = None
        try:
            import numpy as np
            with Image.open(file_path) as image:
                aspect = image.width / max(1, image.height)
                image.draft("RGB", (256, 256))
                if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                    image = image.convert("RGBA")
                    backdrop = Image.new("RGBA", image.size, (128, 128, 128, 255))
                    image = Image.alpha_composite(backdrop, image)
                small = image.convert("RGB").resize((64, 64), Image.Resampling.BOX)
            signature = (aspect, np.asarray(small, dtype=np.uint8))
        except Exception as error:
            logger.debug("Could not build a visual signature for %s: %s", file_path, error)
        with self._visual_cache_lock:
            if len(self._visual_cache) >= 5000:
                self._visual_cache.pop(next(iter(self._visual_cache)))
            self._visual_cache[key] = signature
        return signature

    def _looks_identical(self, file1: str, file2: str) -> bool:
        """Compare real colours and layout, which the greyscale 8x8 hashes cannot see.

        Copies that were resized or recompressed stay within about 0.05 in every
        region. A swapped colour, another page of text, or a different crop does not.
        """
        if self.is_raw_image_file(file1) or self.is_raw_image_file(file2):
            return True  # RAW previews are developed differently from their JPEG.
        first, second = self._visual_signature(file1), self._visual_signature(file2)
        if first is None or second is None:
            return True  # Nothing to compare with, so the hash decision stands.
        import numpy as np
        if abs(first[0] - second[0]) > VISUAL_ASPECT_TOLERANCE * max(first[0], second[0]):
            return False
        a = first[1].astype(np.float32) / 255.0
        b = second[1].astype(np.float32) / 255.0
        regions = np.abs(a - b).mean(axis=2).reshape(8, 8, 8, 8).mean(axis=(1, 3))
        if float(regions.max()) > VISUAL_REGION_TOLERANCE:
            return False
        a, b = a.mean(axis=2), b.mean(axis=2)
        contrast = float(a.std() * b.std())
        if min(a.std(), b.std()) < 0.01:
            return True  # Flat colour: the region check above already decided.
        correlation = float(((a - a.mean()) * (b - b.mean())).mean()) / contrast
        return correlation >= VISUAL_MIN_CORRELATION

    def _split_unconfirmed(
        self,
        groups: Dict[str, List[str]],
        matches: Callable[[str, str], bool],
        workers: int,
        report: Callable[[int, int], None],
    ) -> Dict[str, List[str]]:
        """Keep only files that match their group's reference picture.

        The reference is the largest picture: a thumbnail has too little detail
        to vouch for full-size copies, and could split them apart.
        Files that do not match are compared again among themselves, so two real
        pairs that share one hash end up as two groups. Exact matches on other
        file types (documents, audio, video) pass through untouched.
        """
        def pixels(file_path: str) -> int:
            width, height = self._get_image_pixel_dimensions(file_path)
            return int(width or 0) * int(height or 0)

        confirmed: Dict[str, List[str]] = {}
        pending: List[Tuple[str, List[str]]] = []
        for group_id, files in groups.items():
            files = list(dict.fromkeys(files))
            if group_id.startswith("img_"):
                pending.append((group_id, sorted(files, key=pixels, reverse=True)))
            else:
                confirmed[group_id] = files

        done = 0
        used_ids = set(groups)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while pending and not self.scan_cancelled:
                pairs = [(files[0], other) for _gid, files in pending for other in files[1:]]
                total = done + len(pairs)
                results = []
                for start in range(0, len(pairs), 64):
                    if self.scan_cancelled:
                        return confirmed
                    batch = pairs[start:start + 64]
                    results.extend(executor.map(lambda pair: matches(*pair), batch))
                    done += len(batch)
                    report(done, total)
                verdicts = iter(results)
                leftovers = []
                for group_id, files in pending:
                    kept, rest = [files[0]], []
                    for other in files[1:]:
                        (kept if next(verdicts) else rest).append(other)
                    if len(kept) > 1:
                        confirmed[group_id] = kept
                    if len(rest) > 1:
                        # An earlier check may have used this name for another group.
                        split_id = f"{group_id}_split"
                        while split_id in used_ids:
                            split_id += "_"
                        used_ids.add(split_id)
                        leftovers.append((split_id, rest))
                pending = leftovers
        return confirmed

    def _load_pil_image_for_embedding(self, file_path: str) -> Optional['Image.Image']:
        """Load an image as a PIL RGB image for embedding computation, covering RAW and
        other formats the standard Image.open() can't handle directly."""
        if self.is_raw_image_file(file_path):
            try:
                import rawpy
                with rawpy.imread(file_path) as raw:
                    try:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            import io
                            return Image.open(io.BytesIO(thumb.data)).convert('RGB')
                        return Image.fromarray(thumb.data).convert('RGB')
                    except Exception:
                        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, half_size=True)
                        return Image.fromarray(rgb).convert('RGB')
            except Exception:
                pass  # Fall through to the generic loader below

        try:
            img = self._load_image_from_prefetch(file_path)
            if img is not None:
                return img.convert('RGB')
        except Exception:
            pass

        # Last resort: the grayscale fallback used by OpenCV verification (handles
        # 10-bit TIFF etc.); replicate to 3 channels so preprocessing still works.
        gray = self._load_image_alternative(file_path)
        if gray is not None:
            try:
                return Image.fromarray(gray).convert('RGB')
            except Exception:
                return None
        return None

    def _preprocess_for_embedding(self, pil_img: 'Image.Image') -> 'np.ndarray':
        """Resize/normalize a PIL image into the NCHW float32 tensor the model expects."""
        import numpy as np
        img = pil_img.resize((EMBEDDING_INPUT_SIZE, EMBEDDING_INPUT_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array(EMBEDDING_MEAN, dtype=np.float32)
        std = np.array(EMBEDDING_STD, dtype=np.float32)
        arr = (arr - mean) / std
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        return np.expand_dims(arr, axis=0)  # add batch dim

    def _embedding_provider_order(self) -> List[str]:
        """DirectML first on Windows, then CUDA, then CPU."""
        import onnxruntime as ort
        available = set(ort.get_available_providers())
        order = [
            name for name in (
                "DmlExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            )
            if name in available
        ]
        if "CPUExecutionProvider" not in order:
            order.append("CPUExecutionProvider")
        return order

    def _prepare_cuda_runtime(self) -> None:
        """Expose pip-installed NVIDIA DLLs so the CUDA provider can load."""
        if os.name != "nt":
            return
        try:
            import site
            from pathlib import Path
            bases = []
            try:
                bases.extend(site.getsitepackages())
            except Exception:
                pass
            try:
                user_site = site.getusersitepackages()
                if user_site:
                    bases.append(user_site)
            except Exception:
                pass
            for base in bases:
                nvidia = Path(base) / "nvidia"
                if not nvidia.is_dir():
                    continue
                for bin_dir in nvidia.glob("*/bin"):
                    if not bin_dir.is_dir():
                        continue
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except (AttributeError, OSError):
                        pass
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            logger.debug("CUDA runtime discovery failed", exc_info=True)

    def _open_embedding_session(self, model_path: str):
        import onnxruntime as ort
        self._prepare_cuda_runtime()
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        errors = []
        for provider in self._embedding_provider_order():
            try:
                session = ort.InferenceSession(
                    model_path, sess_options=options, providers=[provider]
                )
                self._embedding_provider = session.get_providers()[0]
                logger.info("Copy-detection model is using %s", self._embedding_provider)
                return session
            except Exception as exc:
                errors.append(f"{provider}: {exc}")
                logger.info("Embedding provider %s is unavailable: %s", provider, exc)
        raise RuntimeError("; ".join(errors))

    def _get_embedding_session(self):
        """Lazily load the ONNX copy-detection model. Returns None (sticky) if unavailable."""
        if self._embedding_session is not None:
            return self._embedding_session
        if self._embedding_session_failed:
            return None

        if not ONNXRUNTIME_AVAILABLE:
            logger.warning("onnxruntime not installed: AI embedding verification unavailable")
            self._embedding_session_failed = True
            return None

        model_path = get_embedding_model_path()
        if not is_embedding_model_downloaded():
            logger.warning(f"Embedding model not found at {model_path}: AI embedding verification unavailable")
            self._embedding_session_failed = True
            return None

        try:
            self._embedding_session = self._open_embedding_session(model_path)
            return self._embedding_session
        except Exception as e:
            logger.warning(f"Failed to load embedding model: {e}")
            self._embedding_session_failed = True
            return None

    def _run_embedding_batch(self, batch):
        """Run one batch. The published SSCD file is batch size 1."""
        session = self._get_embedding_session()
        if session is None:
            return None
        input_name = session.get_inputs()[0].name
        with self._embedding_infer_lock:
            outputs = session.run(None, {input_name: batch})
        return outputs[0]

    def _store_embedding(self, file_path: str, pil_img: 'Image.Image', vec):
        import numpy as np
        vector = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        result = (vector, self._compute_color_signature(pil_img))
        with self._embedding_cache_lock:
            if len(self._embedding_cache) >= self._embedding_cache_max_size:
                self._embedding_cache.pop(next(iter(self._embedding_cache)))
            self._embedding_cache[file_path] = result
        return result

    def _precompute_embeddings(self, paths: List[str]) -> None:
        """Score every candidate image before pair checks, on one inference thread."""
        pending = []
        with self._embedding_cache_lock:
            for file_path in dict.fromkeys(paths):
                if file_path not in self._embedding_cache:
                    pending.append(file_path)
        if not pending or self._get_embedding_session() is None:
            return

        session = self._embedding_session
        shape = session.get_inputs()[0].shape
        batch_size = shape[0] if isinstance(shape[0], int) and shape[0] > 0 else 16
        total = len(pending)
        import numpy as np
        for start in range(0, total, batch_size):
            if self.scan_cancelled:
                return
            chunk = pending[start:start + batch_size]
            tensors = []
            loaded = []
            for file_path in chunk:
                pil_img = self._load_pil_image_for_embedding(file_path)
                if pil_img is None:
                    continue
                tensors.append(self._preprocess_for_embedding(pil_img)[0])
                loaded.append((file_path, pil_img))
            if tensors:
                vectors = self._run_embedding_batch(np.stack(tensors, axis=0))
                if vectors is None:
                    for _, pil_img in loaded:
                        try:
                            pil_img.close()
                        except Exception:
                            pass
                    return
                for (file_path, pil_img), vec in zip(loaded, vectors):
                    try:
                        self._store_embedding(file_path, pil_img, vec)
                    finally:
                        try:
                            pil_img.close()
                        except Exception:
                            pass
            if self.status_callback:
                done = min(total, start + len(chunk))
                device = (self._embedding_provider or "CPU").replace("ExecutionProvider", "")
                try:
                    self.status_callback(f"AI check {done:,}/{total:,} on {device}")
                except Exception:
                    pass

    def _compute_embedding(self, file_path: str) -> Optional['np.ndarray']:
        """Compute (and cache) an L2-normalized SSCD descriptor plus a color signature.

        SSCD already separates unrelated images. The color signature still rejects a
        recolored lookalike that keeps the same layout, which copy-detection training
        treats as a copy.
        """
        with self._embedding_cache_lock:
            cached = self._embedding_cache.get(file_path)
        if cached is not None:
            return cached

        if self._get_embedding_session() is None:
            return None

        pil_img = self._load_pil_image_for_embedding(file_path)
        if pil_img is None:
            return None

        try:
            vectors = self._run_embedding_batch(self._preprocess_for_embedding(pil_img))
            if vectors is None:
                return None
            return self._store_embedding(file_path, pil_img, vectors[0])
        except Exception as e:
            logger.debug(f"DEBUG: Embedding computation failed for {file_path}: {e}")
            return None
        finally:
            try:
                pil_img.close()
            except Exception:
                pass

    def _compute_color_signature(self, pil_img: 'Image.Image') -> 'np.ndarray':
        """Small position-aware color thumbnail (24x24 RGB, 0-1 floats) used as a color
        signature. A whole-image color histogram was tried first, but it discards spatial
        position: a small colored region on a large shared background barely moves a
        global histogram (the background dominates the average), so a product photo
        that's identical except one colored part gets swapped would still look
        "same color" on average. Keeping position lets the comparison catch that."""
        import numpy as np
        small = pil_img.resize((24, 24), Image.Resampling.BILINEAR).convert('RGB')
        return np.asarray(small, dtype=np.float32) / 255.0

    def _color_signature_similarity(self, sig1: 'np.ndarray', sig2: 'np.ndarray', grid: int = 4) -> float:
        """Compare two color signatures by their single most-different grid cell, not the
        average difference — a small swapped region should fail even if it's a small
        fraction of total pixels, which an average (or a histogram) would dilute away."""
        import numpy as np
        size = sig1.shape[0]
        cell = size // grid
        worst_mad = 0.0
        for gy in range(grid):
            for gx in range(grid):
                c1 = sig1[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell]
                c2 = sig2[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell]
                mad = float(np.mean(np.abs(c1 - c2)))
                worst_mad = max(worst_mad, mad)
        return 1.0 - worst_mad

    def _verify_similarity_embedding(self, file1: str, file2: str) -> bool:
        """Confirm a candidate pair with the SSCD descriptor and the color check."""
        import numpy as np
        result1 = self._compute_embedding(file1)
        result2 = self._compute_embedding(file2)
        if result1 is None or result2 is None:
            return False  # Can't verify, so don't confirm as duplicate
        try:
            vec1, sig1 = result1
            vec2, sig2 = result2
            similarity = float(np.dot(vec1, vec2))
            if similarity < self.embedding_similarity_threshold:
                return False
            color_similarity = self._color_signature_similarity(sig1, sig2)
            return color_similarity >= self.embedding_color_similarity_threshold
        except Exception:
            return False

    def _verify_similarity_opencv(self, hash1: str, hash2: str, files1: List[str], files2: List[str], method: str = 'ssim') -> bool:
        """
        Verify image similarity using OpenCV methods, or AI embeddings.

        Methods (speed order, fastest to slowest):
        - 'orb': ORB feature matching (~100x faster than SIFT, good accuracy)
        - 'ssim': Structural Similarity Index (medium speed, high accuracy)
        - 'sift': Scale-Invariant Feature Transform (slowest, highest accuracy)
        - 'embedding': CNN embedding cosine similarity (semantic, most resistant to
          false positives from shared texture/structure; requires onnxruntime + model)

        Args:
            hash1, hash2: Hash strings (not used, but kept for consistency)
            files1, files2: File paths to compare
            method: Verification method ('orb', 'ssim', 'sift', or 'embedding')

        Returns:
            True if images are similar, False otherwise
        """
        if method == 'embedding':
            file1 = files1[0] if files1 else None
            file2 = files2[0] if files2 else None
            if not file1 or not file2 or not os.path.exists(file1) or not os.path.exists(file2):
                return False
            return self._verify_similarity_embedding(file1, file2)

        try:
            import cv2
            import numpy as np
        except ImportError:
            # OpenCV not available: verification cannot run, so reject rather than
            # silently accept unverified pairs as duplicates.
            logger.warning("OpenCV not available: skipping similarity verification, treating candidate as not confirmed")
            return False
        
        try:
            import cv2
            import numpy as np
            
            # Suppress OpenCV warnings for unsupported formats (e.g., 10-bit TIFF, RAW files)
            # Set log level to ERROR (3) to suppress WARN messages before any cv2 operations
            # 0=DEBUG, 1=INFO, 2=WARN, 3=ERROR, 4=SILENT
            try:
                original_log_level = cv2.getLogLevel()
            except:
                original_log_level = 2  # Default to WARN if getLogLevel fails
            
            try:
                cv2.setLogLevel(3)  # Set to ERROR level to suppress WARN messages
            except:
                pass  # If setLogLevel fails, continue anyway
            
            try:
                # Get first file from each group for comparison
                file1 = files1[0] if files1 else None
                file2 = files2[0] if files2 else None
                
                if not file1 or not file2 or not os.path.exists(file1) or not os.path.exists(file2):
                    logger.debug(f"DEBUG: OpenCV {method} verification skipped: files not found or invalid")
                    return False  # Can't verify, so don't confirm as duplicate
                
                # Read images - try OpenCV first, fallback to PIL/rawpy for unsupported formats
                # OpenCV may fail for: 10-bit TIFF, RAW formats (ARW, CR2, NEF, etc.)
                # Use safe imread to handle Windows path encoding issues
                # Suppress OpenCV warnings globally for this verification operation
                try:
                    cv2.setLogLevel(3)  # ERROR level to suppress WARN messages
                except:
                    pass
                
                img1 = self._imread_safe(file1, cv2.IMREAD_GRAYSCALE)
                img2 = self._imread_safe(file2, cv2.IMREAD_GRAYSCALE)
                
                # If OpenCV failed, try alternative methods
                if img1 is None:
                    img1 = self._load_image_alternative(file1)
                    if img1 is None:
                        # Can't read the image, so can't verify: don't confirm as duplicate
                        return False

                if img2 is None:
                    img2 = self._load_image_alternative(file2)
                    if img2 is None:
                        # Can't read the image, so can't verify: don't confirm as duplicate
                        return False

                if img1 is None or img2 is None:
                    return False  # Can't verify, so don't confirm as duplicate
                
                # Resize to same size for comparison (use smaller dimension)
                # Validate images before resizing
                if img1 is None or img2 is None or len(img1.shape) < 2 or len(img2.shape) < 2:
                    logger.debug(f"DEBUG: Invalid images before resize - img1: {img1.shape if img1 is not None else None}, img2: {img2.shape if img2 is not None else None}")
                    return False  # Can't verify, so don't confirm as duplicate

                h1, w1 = img1.shape[:2]
                h2, w2 = img2.shape[:2]

                # Ensure valid dimensions
                if h1 <= 0 or w1 <= 0 or h2 <= 0 or w2 <= 0:
                    logger.debug(f"DEBUG: Invalid image dimensions - img1: {w1}x{h1}, img2: {w2}x{h2}")
                    return False  # Can't verify, so don't confirm as duplicate
                
                target_size = (min(w1, w2, 384), min(h1, h2, 384))  # Max 384x384 for better feature extraction (balance between speed and quality)
                
                try:
                    img1_resized = cv2.resize(img1, target_size, interpolation=cv2.INTER_AREA)
                    img2_resized = cv2.resize(img2, target_size, interpolation=cv2.INTER_AREA)
                except Exception as resize_error:
                    logger.debug(f"DEBUG: Image resize failed: {resize_error} (img1: {w1}x{h1}, img2: {w2}x{h2}, target: {target_size})")
                    return False  # Can't verify, so don't confirm as duplicate
                
                if method == 'orb':
                    logger.debug(f"DEBUG: Calling _verify_orb for {os.path.basename(file1)} <-> {os.path.basename(file2)}")
                    result = self._verify_orb(img1_resized, img2_resized, file1, file2)
                    logger.debug(f"DEBUG: _verify_orb returned: {result}")
                    return result
                elif method == 'sift':
                    return self._verify_sift(img1_resized, img2_resized)
                else:  # 'ssim' or default
                    return self._verify_ssim(img1_resized, img2_resized)
            finally:
                # Restore OpenCV log level
                try:
                    cv2.setLogLevel(original_log_level)
                except:
                    pass
            
        except Exception as e:
            logger.debug(f"DEBUG: OpenCV {method} verification failed: {e}")
            return False  # Can't verify, so don't confirm as duplicate
    
    def _imread_safe(self, file_path: str, flags: int = None) -> Optional['np.ndarray']:
        """
        Safely read image file using OpenCV, handling Windows path encoding issues.
        
        On Windows, OpenCV's cv2.imread() may fail with non-ASCII characters in paths.
        This function tries multiple methods to read the file, prioritizing methods that
        don't trigger OpenCV warnings.
        
        Args:
            file_path: Path to image file
            flags: OpenCV imread flags (default: IMREAD_GRAYSCALE)
            
        Returns:
            Image as numpy array or None if failed
        """
        try:
            import cv2
            import numpy as np
            
            # Set default flags if not provided
            if flags is None:
                flags = cv2.IMREAD_GRAYSCALE
            
            # Check if file exists first
            if not os.path.exists(file_path):
                return None
            
            # Save and set log level at the start to suppress all warnings
            try:
                original_log_level = cv2.getLogLevel()
            except:
                original_log_level = 2  # Default to WARN if getLogLevel fails
            
            try:
                cv2.setLogLevel(3)  # Set to ERROR to suppress WARN messages
            except:
                pass  # If setLogLevel fails, continue anyway
            
            # Check if file is TIFF or DNG format - OpenCV cannot handle 10-bit TIFF and other special formats
            # DNG (Digital Negative) is based on TIFF, so OpenCV may try to read it as TIFF
            # For all TIFF/DNG files, use PIL or rawpy directly to avoid OpenCV warnings
            file_ext = os.path.splitext(file_path.lower())[1]
            is_tiff = file_ext in {'.tif', '.tiff'}
            is_dng = file_ext == '.dng'
            
            # For DNG files, check if it's a RAW file first (use rawpy if available)
            if is_dng and self.is_raw_image_file(file_path):
                # DNG is a RAW format, try rawpy first
                try:
                    import rawpy
                    with rawpy.imread(file_path) as raw:
                        rgb = raw.postprocess(use_camera_wb=True, half_size=False)
                        if len(rgb.shape) == 3:
                            gray = np.dot(rgb[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
                        else:
                            gray = rgb.astype(np.uint8)
                        return gray
                except Exception:
                    # rawpy failed, fall through to PIL
                    pass
            
            # For ALL TIFF files (including DNG if rawpy failed), use PIL directly to avoid OpenCV warnings
            # PIL can handle all TIFF formats including 10-bit, 12-bit, 14-bit, 16-bit, etc.
            if is_tiff or is_dng:
                try:
                    from PIL import Image
                    pil_img = Image.open(file_path)
                    # Convert to grayscale if needed
                    if pil_img.mode != 'L':
                        pil_img = pil_img.convert('L')
                    # Convert PIL image to numpy array (uint8)
                    img_array = np.array(pil_img, dtype=np.uint8)
                    pil_img.close()  # Close the image to free resources
                    return img_array
                except Exception as tiff_error:
                    # PIL failed, try OpenCV as fallback (but this may trigger warnings)
                    logger.debug(f"DEBUG: PIL failed to read TIFF/DNG {os.path.basename(file_path)}, trying OpenCV: {tiff_error}")
                    pass
            
            # Skip OpenCV methods for TIFF/DNG files to avoid warnings
            # These formats should already be handled above with PIL/rawpy
            if not (is_tiff or is_dng):
                # Method 1: Use numpy and cv2.imdecode FIRST (avoids path encoding warnings)
                # This method reads the file as binary and decodes it, bypassing path encoding issues
                try:
                    with open(file_path, 'rb') as f:
                        img_data = np.frombuffer(f.read(), np.uint8)
                        img = cv2.imdecode(img_data, flags)
                        if img is not None:
                            return img
                except (IOError, OSError, UnicodeDecodeError, Exception):
                    # File read failed, try other methods
                    pass
                
                # Method 2: Try standard cv2.imread (works for simple paths)
                try:
                    img = cv2.imread(file_path, flags)
                    if img is not None:
                        return img
                except Exception:
                    pass
                
                # Method 3: Try with Windows long path prefix (Windows-specific)
                # This helps with paths containing special characters
                try:
                    import sys
                    if sys.platform == 'win32':
                        # Use Windows long path prefix to handle special characters
                        if not file_path.startswith('\\\\?\\'):
                            long_path = '\\\\?\\' + os.path.abspath(file_path)
                            img = cv2.imread(long_path, flags)
                            if img is not None:
                                return img
                except Exception:
                    pass
                
                return None
            
            # If we reach here and it's TIFF/DNG but PIL failed, return None
            return None
        except Exception:
            return None
        finally:
            # Restore original log level
            try:
                cv2.setLogLevel(original_log_level)
            except:
                pass
    
    def _load_image_alternative(self, file_path: str) -> Optional['np.ndarray']:
        """
        Load image using alternative methods when OpenCV fails.
        Handles: 10-bit TIFF, RAW formats (ARW, CR2, NEF, etc.)
        
        Args:
            file_path: Path to image file
            
        Returns:
            Grayscale numpy array or None if failed
        """
        try:
            import numpy as np
            import cv2
            
            # Suppress OpenCV warnings during alternative loading
            try:
                original_log_level = cv2.getLogLevel()
            except:
                original_log_level = 2
            
            try:
                cv2.setLogLevel(3)  # Set to ERROR to suppress WARN messages
            except:
                pass
            
            try:
                # Check if it's a RAW file
                if self.is_raw_image_file(file_path):
                    # Try rawpy for RAW files
                    try:
                        import rawpy
                        with rawpy.imread(file_path) as raw:
                            # Extract RGB image and convert to grayscale
                            rgb = raw.postprocess(use_camera_wb=True, half_size=False)
                            # Convert RGB to grayscale using standard weights
                            if len(rgb.shape) == 3:
                                gray = np.dot(rgb[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
                            else:
                                gray = rgb.astype(np.uint8)
                            return gray
                    except Exception:
                        # rawpy failed, try PIL
                        pass
                
                # Try PIL for other formats (10-bit TIFF, etc.)
                try:
                    from PIL import Image
                    pil_img = Image.open(file_path)
                    # Convert to grayscale if needed
                    if pil_img.mode != 'L':
                        pil_img = pil_img.convert('L')
                    # Convert PIL image to numpy array
                    return np.array(pil_img, dtype=np.uint8)
                except Exception:
                    # Both methods failed
                    return None
            finally:
                # Restore OpenCV log level
                try:
                    cv2.setLogLevel(original_log_level)
                except:
                    pass
                
        except Exception:
            return None
    
    def _get_orb_descriptors(self, file_path: str, img: 'np.ndarray') -> tuple:
        """
        Get ORB descriptors for an image, using cache if available.
        Supports GPU acceleration if available and enabled.
        Includes image preprocessing to improve feature extraction for low-contrast images.
        
        Args:
            file_path: Path to the image file (for caching)
            img: Grayscale image (numpy array)
            
        Returns:
            Tuple of (keypoints, descriptors) or (None, None) on error
        """
        try:
            import cv2
            import numpy as np
            
            # The frame size depends on the pair, and keypoints are positions in it.
            cache_key = (file_path, img.shape)
            with self._orb_cache_lock:
                if cache_key in self._orb_cache:
                    return self._orb_cache[cache_key]
            
            # Preprocess image to improve feature extraction for low-contrast images
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance contrast
            processed_img = img.copy()
            img_min, img_max = img.min(), img.max()
            
            # Only apply enhancement if image has low contrast (range < 100)
            if img_max - img_min < 100 and img_max - img_min > 0:
                try:
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    processed_img = clahe.apply(img)
                except Exception:
                    # If CLAHE fails, try simple histogram equalization
                    try:
                        processed_img = cv2.equalizeHist(img)
                    except Exception:
                        processed_img = img  # Fallback to original
            
            # Use GPU acceleration if available and enabled
            if self.use_orb_gpu:
                try:
                    # Upload image to GPU
                    gpu_img = cv2.cuda_GpuMat()
                    gpu_img.upload(processed_img)
                    
                    # Create ORB detector on GPU (note: OpenCV doesn't have direct GPU ORB,
                    # but we can use GPU for image processing and CPU for ORB)
                    # Optimized parameters for duplicate detection (2-3x faster)
                    orb = cv2.ORB_create(
                        nfeatures=150,       # Reduced from 300 (faster matching, sufficient for duplicates)
                        fastThreshold=25,    # Increased from 20 (fewer keypoints, faster detection)
                        scaleFactor=1.3,     # Larger scale factor (fewer pyramid levels)
                        nlevels=6,           # Fewer levels (less scale invariance, faster)
                        edgeThreshold=15     # Ignore edges (cleaner features)
                    )
                    
                    # Download back to CPU for ORB (ORB doesn't have GPU implementation in OpenCV)
                    # However, we can use GPU for resizing/processing if needed
                    cpu_img = gpu_img.download()
                    kp, des = orb.detectAndCompute(cpu_img, None)
                except Exception as gpu_error:
                    logger.debug(f"DEBUG: GPU ORB failed, falling back to CPU: {gpu_error}")
                    # Optimized parameters for duplicate detection
                    orb = cv2.ORB_create(
                        nfeatures=150,
                        fastThreshold=25,
                        scaleFactor=1.3,
                        nlevels=6,
                        edgeThreshold=15
                    )
                    kp, des = orb.detectAndCompute(processed_img, None)
            else:
                # Standard CPU implementation - optimized for duplicate detection (2-3x faster)
                orb = cv2.ORB_create(
                    nfeatures=150,       # Down from 300 (faster matching, still accurate for duplicates)
                    fastThreshold=25,    # Up from 20 (fewer keypoints)
                    scaleFactor=1.3,     # Larger than default 1.2 (fewer pyramid levels)
                    nlevels=6,           # Down from default 8 (faster)
                    edgeThreshold=15     # Filter edge keypoints (cleaner features)
                )
                kp, des = orb.detectAndCompute(processed_img, None)
            
            # Validate image before computing descriptors
            if img is None or img.size == 0:
                logger.debug(f"DEBUG: ORB descriptor computation failed: invalid image for {os.path.basename(file_path) if file_path else 'unknown'}")
                return (None, None)
            
            # Check if descriptors were computed successfully
            if des is None:
                logger.debug(f"DEBUG: ORB descriptor computation returned None for {os.path.basename(file_path) if file_path else 'unknown'} (image shape: {img.shape})")
                return (None, None)
            
            # Cache the result with size limiting
            if len(des) >= 10:
                with self._orb_cache_lock:
                    # Enforce cache size limit to prevent unbounded growth
                    if len(self._orb_cache) >= self._orb_cache_max_size:
                        # Remove oldest entry (FIFO eviction)
                        oldest_key = next(iter(self._orb_cache))
                        self._orb_cache.pop(oldest_key, None)
                    self._orb_cache[cache_key] = (kp, des)
                return (kp, des)
            else:
                logger.debug(f"DEBUG: ORB descriptor computation: insufficient features ({len(des)} < 10) for {os.path.basename(file_path) if file_path else 'unknown'} (image shape: {img.shape})")
                return (None, None)
            
        except Exception as e:
            logger.debug(f"DEBUG: ORB descriptor computation error for {os.path.basename(file_path) if file_path else 'unknown'}: {e}")
            return (None, None)
    
    def _verify_orb(self, img1: 'np.ndarray', img2: 'np.ndarray', file1: str = None, file2: str = None) -> bool:
        """
        Verify similarity using ORB (Oriented FAST and Rotated BRIEF).
        Fastest method (~100x faster than SIFT), good accuracy.
        Uses cached descriptors if file paths are provided.
        Supports GPU-accelerated matching if available.
        
        Args:
            img1, img2: Grayscale images (numpy arrays)
            file1, file2: Optional file paths for caching
            
        Returns:
            True if images are similar (enough matching features)
        """
        try:
            import cv2
            import numpy as np
            
            kp1, des1 = self._get_orb_descriptors(file1, img1)
            kp2, des2 = self._get_orb_descriptors(file2, img2)
            if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
                # Too little texture for features. A histogram ignores position, so
                # two different plain pictures used to pass. Compare the layout.
                return bool(file1 and file2) and self._looks_identical(file1, file2)
            
            # Optimized matching: Use BFMatcher with early termination
            # For ORB, BFMatcher with Hamming distance is faster than FLANN for binary descriptors
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des1, des2, k=2)
            
            # Apply ratio test (Lowe's ratio test) with early termination
            good_matches = []
            # Use descriptor count instead of keypoint count (more reliable)
            min_features = min(len(des1), len(des2))
            required_matches = max(4, math.ceil(min_features * 0.12))
            
            # Early termination: if we can't possibly get enough matches, return early
            if len(matches) < required_matches:
                return False
            
            # Both pictures were scaled to the same frame, so a feature of a true copy
            # sits in the same place. Matches elsewhere are repeated texture.
            max_shift = 0.06 * max(img1.shape[:2])
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    (x1, y1), (x2, y2) = kp1[m.queryIdx].pt, kp2[m.trainIdx].pt
                    moved = abs(x1 - x2) > max_shift or abs(y1 - y2) > max_shift
                    if m.distance < 0.75 * n.distance and not moved:
                        good_matches.append(m)
                        # Early termination: if we already have enough matches, stop checking
                        if len(good_matches) >= required_matches:
                            break
            
            # Calculate match ratio using descriptor count (more reliable than keypoint count)
            match_ratio = len(good_matches) / min_features
            result = len(good_matches) >= required_matches
            # Use descriptor count for display (more reliable than keypoint count)
            kp1_count = len(kp1) if kp1 is not None else len(des1)
            kp2_count = len(kp2) if kp2 is not None else len(des2)
            logger.debug(f"DEBUG: ORB match details: {len(good_matches)} good matches out of {kp1_count}/{kp2_count} features, ratio={match_ratio:.3f}, threshold=0.12, result={result}")
            return result
            
        except Exception as e:
            logger.debug(f"DEBUG: ORB verification error: {e}")
            return False
    
    def _verify_sift(self, img1: 'np.ndarray', img2: 'np.ndarray') -> bool:
        """
        Verify similarity using SIFT (Scale-Invariant Feature Transform).
        Slowest but most accurate method.
        
        Args:
            img1, img2: Grayscale images (numpy arrays)
            
        Returns:
            True if images are similar (enough matching features)
        """
        try:
            import cv2
            import numpy as np
            
            # Initialize SIFT detector
            sift = cv2.SIFT_create(nfeatures=500)  # Limit features for speed
            
            # Find keypoints and descriptors
            kp1, des1 = sift.detectAndCompute(img1, None)
            kp2, des2 = sift.detectAndCompute(img2, None)
            
            # Check if keypoints and descriptors are valid
            if kp1 is None or kp2 is None or des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
                # Not enough features, likely not similar
                return False
            
            # Match features using FLANN matcher (faster than BF for SIFT)
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(des1, des2, k=2)
            
            # Apply ratio test (Lowe's ratio test)
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:  # Ratio threshold
                        good_matches.append(m)
            
            # Calculate match ratio using descriptor count (more reliable than keypoint count)
            min_features = min(len(des1), len(des2))
            match_ratio = len(good_matches) / min_features
            
            # Threshold: at least 12% of features should match for duplicates (reduced from 0.15 to 0.12 for consistency)
            return match_ratio >= 0.12
            
        except Exception as e:
            logger.debug(f"DEBUG: SIFT verification error: {e}")
            return False
    
    def _verify_ssim(self, img1: 'np.ndarray', img2: 'np.ndarray') -> bool:
        """
        Verify similarity using SSIM (Structural Similarity Index).
        Medium speed, high accuracy.
        
        Args:
            img1, img2: Grayscale images (numpy arrays)
            
        Returns:
            True if images are similar (SSIM > 0.85)
        """
        try:
            import cv2
            import numpy as np
            
            # Using a simplified SSIM calculation (mean squared error normalized)
            # Full SSIM is more complex but this approximation is faster
            diff = cv2.absdiff(img1, img2).astype(np.float32)  # uint8 overflows when squared
            mse = np.mean(diff ** 2)
            
            # Normalize MSE to 0-1 scale (assuming 8-bit images, max value 255)
            normalized_mse = mse / (255.0 ** 2)
            
            # Convert MSE to similarity score (lower MSE = higher similarity)
            # SSIM-like score: 1.0 = identical, 0.0 = completely different
            similarity = 1.0 - min(1.0, normalized_mse)
            
            # Threshold: 0.85 means images are 85% similar
            return similarity >= 0.85
            
        except Exception as e:
            logger.debug(f"DEBUG: SSIM verification error: {e}")
            return False
    
    def verify_group_before_deletion(self, group_files: List[str]) -> bool:
        """
        Perform on-demand ORB verification for a group of potential duplicates.
        Call this before deleting files when defer_orb_verification is enabled.
        
        For large datasets (10K+ images), ORB verification is deferred to deletion time
        to provide 5-10x speedup during scan. This method verifies the group on-demand.
        
        Args:
            group_files: List of file paths in the duplicate group
            
        Returns:
            True if group is verified as duplicates (safe to delete selections)
            False if verification fails (group may contain false positives)
        """
        # If ORB verification is disabled or not deferred, always return True
        if not self.opencv_verification_method or not self.defer_orb_verification:
            return True
        
        # Need at least 2 files to verify
        if len(group_files) < 2:
            return True
        
        try:
            # Verify first file against second as representative check
            # This is much faster than checking all pairs and sufficient for most cases
            # If the hash matched them, they're likely duplicates; ORB just reduces false positives
            result = self._verify_similarity_opencv(
                "", "",  # Hash strings not needed for direct file comparison
                [group_files[0]], [group_files[1]], 
                method=self.opencv_verification_method
            )
            
            if result:
                logger.debug(f"DEBUG: On-demand ORB verification PASSED for group: {os.path.basename(group_files[0])} <-> {os.path.basename(group_files[1])}")
            else:
                logger.debug(f"DEBUG: On-demand ORB verification FAILED for group: {os.path.basename(group_files[0])} <-> {os.path.basename(group_files[1])}")
                logger.debug(f"DEBUG: This group may contain false positives. Review manually before deletion.")
            
            return result
        except Exception as e:
            logger.debug(f"DEBUG: On-demand verification error: {e}")
            # On error, default to accepting (hash matching is already reliable)
            return True
    
    @staticmethod
    @lru_cache(maxsize=500_000)
    def _file_basename_lower(file_path: str) -> str:
        return os.path.splitext(os.path.basename(file_path))[0].lower()

    def _prefilter_from_size_groups(
        self,
        size_groups: Dict[int, List[str]],
        file_metadata: Dict[str, Tuple[int, float]],
        phase_num: Optional[int] = None,
        total_phases: Optional[int] = None,
    ) -> Tuple[Dict[str, List[str]], List[str]]:
        """
        Fast exact-duplicate prefilter using Phase-1 size_groups (no re-indexing).

        Single-file size groups cannot contain same-size duplicates, so they are
        appended to remaining_files in one bulk pass. Only multi-file groups run
        the name+timestamp and size-pair checks.
        """
        exact_duplicate_groups: Dict[str, List[str]] = {}
        remaining_files: List[str] = []
        group_id_counter = 0
        last_ui_report = time.time()
        report_ui = phase_num is not None and total_phases is not None

        multi_groups = [(size, files) for size, files in size_groups.items() if len(files) >= 2]
        total_multi = len(multi_groups)

        for files in size_groups.values():
            if len(files) == 1:
                remaining_files.append(files[0])

        logger.debug(
            "DEBUG: _prefilter_from_size_groups: %d single-file groups (fast path), "
            "%d multi-file groups to check",
            len(size_groups) - total_multi,
            total_multi,
        )

        if report_ui and total_multi > 0:
            self._report_scan_progress(
                phase_num,
                total_phases,
                0.1,
                f"Checking {total_multi:,} multi-file size groups for exact duplicates...",
                force=True,
            )

        for idx, (size, size_group_files) in enumerate(multi_groups, 1):
            if self.scan_cancelled:
                return exact_duplicate_groups, remaining_files

            now = time.time()
            if report_ui and (now - last_ui_report >= 0.5 or idx == total_multi):
                last_ui_report = now
                phase_progress = 0.1 + 0.9 * (idx / total_multi)
                self._report_scan_progress(
                    phase_num,
                    total_phases,
                    phase_progress,
                    (
                        f"Checking multi-file groups {idx:,}/{total_multi:,} "
                        f"({len(exact_duplicate_groups):,} exact groups found)..."
                    ),
                    force=True,
                )

            matched_in_group: Set[str] = set()
            name_mtime_groups: Dict[Tuple[str, float], List[str]] = defaultdict(list)
            for file_path in size_group_files:
                meta = file_metadata.get(file_path)
                if not meta:
                    continue
                _size, mtime = meta
                basename = self._file_basename_lower(file_path)
                name_mtime_groups[(basename, mtime)].append(file_path)

            for group_files in name_mtime_groups.values():
                if len(group_files) < 2:
                    continue
                # Same name, size, and timestamp is a strong hint, not proof.
                # Confirm the bytes actually match before skipping the hash phase.
                for cluster in self._cluster_by_partial_hash(group_files):
                    group_id = f"exact_size_name_ts_{group_id_counter}_{size}"
                    exact_duplicate_groups[group_id] = cluster
                    matched_in_group.update(cluster)
                    group_id_counter += 1

            remaining_files.extend(
                file_path for file_path in size_group_files if file_path not in matched_in_group
            )

        if report_ui:
            self._report_scan_progress(
                phase_num,
                total_phases,
                1.0,
                (
                    f"Exact-duplicate filter done: {len(exact_duplicate_groups):,} groups, "
                    f"{len(remaining_files):,} files need hashing"
                ),
                force=True,
            )
        logger.debug(
            "DEBUG: _prefilter_from_size_groups done: %d exact groups, %d remaining files",
            len(exact_duplicate_groups),
            len(remaining_files),
        )
        return exact_duplicate_groups, remaining_files

    def _prefilter_exact_duplicates(
        self,
        files: List[str],
        cached_metadata: Optional[Dict[str, Tuple[int, float]]] = None,
        phase_num: Optional[int] = None,
        total_phases: Optional[int] = None,
        progress_base: float = 0.0,
        progress_scale: float = 1.0,
    ) -> tuple:
        """Build size groups from a file list, then run the optimized size-group prefilter."""
        if len(files) < 2:
            return {}, files

        metadata: Dict[str, Tuple[int, float]] = dict(cached_metadata or {})
        size_groups: Dict[int, List[str]] = defaultdict(list)
        files_to_stat: List[str] = []

        for fp in files:
            if fp in metadata:
                size, mtime = metadata[fp]
                size_groups[size].append(fp)
            else:
                files_to_stat.append(fp)

        if files_to_stat:
            def get_file_stat(fp: str):
                try:
                    st = os.stat(fp)
                    return fp, st.st_size, st.st_mtime
                except (OSError, PermissionError):
                    return fp, None, None

            with ThreadPoolExecutor(max_workers=min(32, self.max_workers * 2)) as executor:
                for fp, size, mtime in executor.map(get_file_stat, files_to_stat):
                    if self.scan_cancelled:
                        return {}, files
                    if size is not None:
                        size_groups[size].append(fp)
                        metadata[fp] = (size, mtime)

        return self._prefilter_from_size_groups(
            size_groups,
            metadata,
            phase_num=phase_num,
            total_phases=total_phases,
        )

    def _merge_raw_jpeg_by_timestamp(self, duplicate_groups: Dict[str, List[str]], time_threshold: float = 5.0) -> Dict[str, List[str]]:
        """
        Merge RAW and JPEG files that have similar timestamps into the same group.
        
        This helps identify the same photo in different formats (RAW and JPEG) even if
        they have different perceptual hashes due to processing differences.
        
        Args:
            duplicate_groups: Dictionary mapping hash values to lists of file paths
            time_threshold: Maximum time difference in seconds to consider files as related (default: 5.0)
        
        Returns:
            Updated duplicate_groups dictionary with RAW/JPEG pairs merged
        """
        if not duplicate_groups:
            return duplicate_groups
        
        # Collect all files with their timestamps and types
        file_info = {}  # path -> (mtime, is_raw, hash_value)
        
        for hash_val, files in duplicate_groups.items():
            for file_path in files:
                try:
                    st = os.stat(file_path)
                    mtime = st.st_mtime
                    is_raw = self.is_raw_image_file(file_path)
                    file_info[file_path] = (mtime, is_raw, hash_val)
                except (OSError, PermissionError):
                    continue
        
        # Find RAW/JPEG pairs with similar timestamps
        merged_groups = duplicate_groups.copy()
        processed_pairs = set()
        
        # Group by the real photo stem. Stripping every underscore turned
        # IMG_0001 and IMG_0002 into the same key and merged unrelated bursts.
        base_name_groups = defaultdict(list)
        for file_path, (mtime, is_raw, hash_val) in file_info.items():
            base_name_groups[self._photo_stem(file_path)].append((file_path, mtime, is_raw, hash_val))
        
        # Check for RAW/JPEG pairs that share a stem and were taken together
        for base_name, files in base_name_groups.items():
            if not base_name or len(files) < 2:
                continue
            
            # Separate RAW and JPEG files
            raw_files = [(fp, mt, h) for fp, mt, is_raw, h in files if is_raw]
            jpeg_files = [(fp, mt, h) for fp, mt, is_raw, h in files if not is_raw and self.is_image_file(fp)]
            
            # Try to match RAW and JPEG files with similar timestamps
            for raw_path, raw_mtime, raw_hash in raw_files:
                for jpeg_path, jpeg_mtime, jpeg_hash in jpeg_files:
                    # Skip if already in the same group
                    if raw_hash == jpeg_hash:
                        continue
                    
                    # Check timestamp difference
                    time_diff = abs(raw_mtime - jpeg_mtime)
                    if time_diff <= time_threshold:
                        # Merge the two groups
                        pair_key = tuple(sorted([raw_hash, jpeg_hash]))
                        if pair_key in processed_pairs:
                            continue
                        processed_pairs.add(pair_key)
                        
                        # Use the smaller hash as the key (for consistency)
                        target_hash = min(raw_hash, jpeg_hash)
                        source_hash = max(raw_hash, jpeg_hash)
                        
                        if target_hash in merged_groups and source_hash in merged_groups:
                            # Merge source group into target group
                            target_files = set(merged_groups[target_hash])
                            source_files = set(merged_groups[source_hash])
                            merged_groups[target_hash] = list(target_files | source_files)
                            # Remove the source group
                            del merged_groups[source_hash]
                            logger.debug(f"DEBUG: Merged RAW/JPEG pair by timestamp: {os.path.basename(raw_path)} and {os.path.basename(jpeg_path)} (time diff: {time_diff:.2f}s)")
        
        return merged_groups
    
    def scan_duplicate_files(self, scan_paths: List[str], use_imagehash: bool = False, use_multi_hash: bool = True, use_orb_verification: bool = False, use_embedding_verification: bool = False):
        """
        Main scanning function.

        Args:
            scan_paths: List of directory paths to scan
            use_imagehash: Whether to use perceptual hashing for images and videos
            use_multi_hash: If True, use multi-algorithm hash; if False, use single algorithm (phash)
            use_orb_verification: If True, use ORB verification for perceptual hash matches
            use_embedding_verification: If True, use CNN embedding similarity instead of ORB
                (takes precedence over use_orb_verification if both are set)
        """
        try:
            self.scan_cancelled = False
            self.use_imagehash = use_imagehash and IMAGEHASH_AVAILABLE
            self.use_multi_hash = use_multi_hash if self.use_imagehash else False

            # Set verification method: embedding takes precedence over ORB if both are set
            if use_embedding_verification:
                self.opencv_verification_method = 'embedding'
            elif use_orb_verification:
                self.opencv_verification_method = 'orb'
            else:
                self.opencv_verification_method = None

            # Debug: Log hash mode and availability
            logger.debug(f"DEBUG: scan_duplicate_files called with use_imagehash={use_imagehash}, use_multi_hash={use_multi_hash}, use_orb_verification={use_orb_verification}, use_embedding_verification={use_embedding_verification}")
            logger.debug(f"DEBUG: Final settings: use_imagehash={self.use_imagehash}, use_multi_hash={self.use_multi_hash}, opencv_method={self.opencv_verification_method}")

            # Check OpenCV availability (already imported at module level)
            if OPENCV_AVAILABLE:
                try:
                    import cv2
                    logger.debug(f"DEBUG: OpenCV available: {OPENCV_AVAILABLE}")
                    logger.debug(f"DEBUG: OpenCV version: {cv2.__version__}")
                except:
                    pass
            
            self.file_groups = defaultdict(list)
            self.files_scanned = 0
            self.total_files = 0
            
            # Reset cache stats
            with self._phash_stats_lock:
                self._phash_cache_lookups = 0
                self._phash_cache_hits = 0
                self._phash_cache_misses = 0
                self._phash_cache_puts = 0
                self._md5_cache_lookups = 0
                self._md5_cache_hits = 0
                self._md5_cache_misses = 0
                self._md5_cache_puts = 0
            
            if self.use_imagehash and self.phash_cache_enabled:
                self._ensure_phash_db()
            
            # Phase 1: Collect files by size
            size_groups = defaultdict(list)
            size_groups_lock = threading.Lock()
            total_collected = [0]
            total_collected_lock = threading.Lock()
            total_image_files = [0]
            total_image_files_lock = threading.Lock()
            all_image_files = []
            all_image_files_lock = threading.Lock()
            file_metadata = {}
            file_metadata_lock = threading.Lock()
            
            logger.debug(f"DEBUG: Engine scan_duplicate_files called with paths={scan_paths}")
            logger.debug(f"DEBUG: use_imagehash={self.use_imagehash}")
            
            # Phase 1: Collect files
            # Calculate total phases: base phases + ORB verification phase if enabled
            base_phases = 4 if not self.use_imagehash else 3  # Phase 3 skipped if using imagehash
            total_phases = base_phases + (1 if self.opencv_verification_method else 0)
            phase_num = 1
            # Reset progress bar to 0% for Phase 1 (each phase has its own progress bar)
            self.progress_callback(0.0)
            if self.use_imagehash:
                logger.debug("DEBUG: Calling status_callback: Collecting files (ImageHash enabled)...")
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Collecting files...")
            else:
                logger.debug("DEBUG: Calling status_callback: Collecting files...")
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Collecting files...")
            
            scan_tasks = list(scan_paths)
            if len(scan_tasks) == 1:
                try:
                    root_path = scan_tasks[0]
                    subdirs = []
                    try:
                        with os.scandir(root_path) as it:
                            for entry in it:
                                try:
                                    if entry.is_dir(follow_symlinks=False):
                                        if entry.name.lower() not in self._get_system_dirs():
                                            subdirs.append(entry.path)
                                    elif entry.is_file(follow_symlinks=False):
                                        if entry.name.startswith('._'):
                                            continue
                                        
                                        # Only process supported file types (images, videos, audio, PDFs, EPUBs)
                                        if not self.is_supported_file(entry.name):
                                            continue
                                        
                                        st = entry.stat(follow_symlinks=False)
                                        if st.st_size > 0:
                                            size_groups[st.st_size].append(entry.path)
                                            total_collected[0] += 1
                                            if self.is_image_file(entry.name):
                                                total_image_files[0] += 1
                                                if self.use_imagehash:
                                                    all_image_files.append(entry.path)
                                            file_metadata[entry.path] = (st.st_size, st.st_mtime)
                                except (OSError, PermissionError):
                                    continue
                    except Exception:
                        pass
                    
                    # Files directly in this folder were collected above. Keeping the
                    # folder as a task when it has no subfolders listed each file twice,
                    # and every file came back as a duplicate of itself.
                    scan_tasks = subdirs
                except Exception:
                    scan_tasks = scan_paths
            
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = []
                for path in scan_tasks:
                    if self.scan_cancelled:
                        return
                    future = executor.submit(
                        self.collect_files_by_size,
                        path, size_groups, total_collected, size_groups_lock, total_collected_lock,
                        total_image_files, total_image_files_lock,
                        all_image_files if self.use_imagehash else None,
                        all_image_files_lock if self.use_imagehash else None,
                        file_metadata, file_metadata_lock
                    )
                    futures.append(future)
                
                last_status_update = 0
                last_update_time = time.time()
                min_update_interval = 0.2  # 200ms minimum between collection status updates
                
                for future in as_completed(futures):
                    if self.scan_cancelled:
                        executor.shutdown(wait=False, cancel_futures=True)
                        return
                    try:
                        future.result()
                        # Update status periodically during collection with throttling
                        current_time = time.time()
                        with total_collected_lock:
                            count = total_collected[0]
                        
                        # Update if: (1) 1000+ files since last update, OR (2) 200ms+ since last update
                        if (count - last_status_update >= 1000) or (current_time - last_update_time >= min_update_interval):
                            # Estimate total files for progress calculation (use a reasonable estimate)
                            # For Phase 1, we don't know total yet, so use a conservative estimate
                            # Each phase has its own progress bar (0-100% per phase)
                            estimated_total = max(count * 2, 10000)  # Conservative estimate
                            phase_progress = min(count / estimated_total, 1.0) if estimated_total > 0 else 0.0
                            # Pass phase progress (0.0-1.0) instead of overall progress
                            self.progress_callback(phase_progress)
                            self.status_callback(f"{phase_num}/{total_phases} Scanning: Collected {count:,} files...")
                            last_status_update = count
                            last_update_time = current_time
                    except Exception as e:
                        logger.debug(f"Scan task error: {e}")
                        continue
                
                # Final status update for Phase 1
                with total_collected_lock:
                    final_count = total_collected[0]
                with total_image_files_lock:
                    img_count = total_image_files[0]
                # Phase 1 complete: set progress to 100% (1.0) for this phase
                self.progress_callback(1.0)
                if img_count > 0:
                    self.status_callback(f"{phase_num}/{total_phases} Scanning: Collected {final_count:,} files ({img_count:,} images)")
                else:
                    self.status_callback(f"{phase_num}/{total_phases} Scanning: Collected {final_count:,} files")
            
            # Selected folders can overlap. A file reached twice is still one file.
            for size, paths in size_groups.items():
                if len(paths) > 1:
                    size_groups[size] = list(
                        {os.path.normcase(os.path.normpath(path)): path for path in paths}.values()
                    )
            
            # Phase 2: Filter potential duplicates
            phase_num = 2
            logger.debug(f"DEBUG: Phase 2 - Filtering potential duplicates (total_collected={total_collected[0]})")
            self._begin_scan_phase(
                phase_num,
                total_phases,
                "Preparing exact-duplicate filter...",
            )
            potential_duplicates_by_size = []
            logger.debug(f"DEBUG: Phase 2 - Initializing filtering, use_imagehash={self.use_imagehash}")
            
            # Pre-filter using Phase-1 size_groups directly (no re-indexing of 300k+ files)
            exact_duplicate_groups, potential_duplicates_by_size = self._prefilter_from_size_groups(
                size_groups,
                file_metadata,
                phase_num=phase_num,
                total_phases=total_phases,
            )
            exact_duplicate_count = sum(len(files) for files in exact_duplicate_groups.values())
            # One file stands in for each exact group, so renamed or resized copies
            # elsewhere join that group instead of showing up as a second one.
            potential_duplicates_by_size.extend(files[0] for files in exact_duplicate_groups.values())
            
            if exact_duplicate_count > 0:
                logger.debug(f"DEBUG: Pre-filtered {exact_duplicate_count} files as exact duplicates (skipping hash calculation)")
                logger.debug(f"DEBUG: Found {len(exact_duplicate_groups)} exact duplicate groups by size/name+timestamp")
            
            logger.debug(f"DEBUG: Found {len(potential_duplicates_by_size)} potential duplicate files (need hash calculation)")
            self._report_scan_progress(
                phase_num,
                total_phases,
                1.0,
                (
                    f"Filtering complete: {len(potential_duplicates_by_size):,} files need hashing, "
                    f"{len(exact_duplicate_groups):,} exact groups found"
                ),
                force=True,
            )
            if not potential_duplicates_by_size:
                self._flush_cache_writes()
                if exact_duplicate_groups:
                    if self.use_imagehash:
                        exact_duplicate_groups = self._merge_raw_jpeg_by_timestamp(exact_duplicate_groups)
                    self.status_callback("Scan complete.")
                    self.file_groups_raw = dict(exact_duplicate_groups)
                    self.results_callback(dict(exact_duplicate_groups))
                else:
                    self.status_callback("No duplicate files found.")
                    self.results_callback({})
                return
            
            # Phase 3: Partial hash pre-filtering (if not using imagehash)
            files_to_full_hash = []
            
            if self.use_imagehash:
                image_files = []
                non_image_files = []
                for fp in potential_duplicates_by_size:
                    if self.is_image_file(fp):
                        image_files.append(fp)
                    else:
                        non_image_files.append(fp)
                
                files_to_full_hash.extend(image_files)
                
                if non_image_files:
                    # Phase 2 for imagehash mode (3 phases total)
                    phase_num = 2
                    # Reset progress bar to 0% for partial hashing phase
                    self.progress_callback(0.0)
                    self.status_callback(f"{phase_num}/{total_phases} Scanning: Checking file contents {len(non_image_files):,} files...")
                    partial_groups = self.perform_partial_hashing(non_image_files, phase_num=phase_num, total_phases=total_phases)
                    for files in partial_groups.values():
                        if len(files) > 1:
                            files_to_full_hash.extend(files)
            else:
                # Phase 3 for non-imagehash mode (4 phases total)
                phase_num = 3
                # Reset progress bar to 0% for partial hashing phase
                self.progress_callback(0.0)
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Checking file contents {len(potential_duplicates_by_size):,} files...")
                partial_groups = self.perform_partial_hashing(potential_duplicates_by_size, phase_num=phase_num, total_phases=total_phases)
                for files in partial_groups.values():
                    if len(files) > 1:
                        files_to_full_hash.extend(files)
            
            files_to_full_hash = list(dict.fromkeys(files_to_full_hash))

            # Tier-1 phash screening: skip full multi-hash for images with unique phash
            if self.use_imagehash and self.use_multi_hash and IMAGEHASH_AVAILABLE:
                tier_phase = 4 if not self.use_imagehash else 3
                image_files_for_tier = []
                non_tier_files = []
                for fp in files_to_full_hash:
                    ext = os.path.splitext(fp)[1].lower()
                    if ext in self.VIDEO_EXTENSIONS:
                        non_tier_files.append(fp)
                    elif self.is_image_file(fp):
                        image_files_for_tier.append(fp)
                    else:
                        non_tier_files.append(fp)

                if image_files_for_tier:
                    phash_candidates = self._find_phash_candidate_files(
                        image_files_for_tier,
                        phase_num=tier_phase,
                        total_phases=total_phases,
                    )
                    files_to_full_hash = list(dict.fromkeys(non_tier_files + list(phash_candidates)))
                    logger.debug(
                        f"DEBUG: Tier-1 reduced full-hash set from "
                        f"{len(non_tier_files) + len(image_files_for_tier)} to {len(files_to_full_hash)} files"
                    )

            self.total_files = len(files_to_full_hash)
            logger.debug(f"DEBUG: {self.total_files} files to hash")
            
            if self.total_files == 0:
                if exact_duplicate_groups:
                    self._flush_cache_writes()
                    self.status_callback("Scan complete.")
                    self.results_callback(dict(exact_duplicate_groups))
                    return
                self.status_callback("No files to hash.")
                self.results_callback({})
                return
            
            # Phase 4: Full hash calculation (or Phase 3 if using imagehash)
            phase_num = 4 if not self.use_imagehash else 3
            self._begin_scan_phase(
                phase_num,
                total_phases,
                f"Comparing file 0/{self.total_files:,}",
            )
            hash_groups = defaultdict(list)
            processed = 0
            
            # Optimized progress update interval:
            # - For small batches (< 100 files): update every file (real-time)
            # - For medium batches (100-1000 files): update every 10 files
            # - For large batches (> 1000 files): update every 1% or every 50 files, whichever is more frequent
            # This balances real-time feedback with performance
            if self.total_files < 100:
                progress_update_interval = 1  # Every file for small batches
            elif self.total_files < 1000:
                progress_update_interval = 10  # Every 10 files for medium batches
            else:
                # For large batches, update every 1% or every 50 files (whichever is smaller)
                progress_update_interval = min(max(1, self.total_files // 100), 50)
            
            # Time-based throttling: update at most once per 100ms to avoid UI overload
            last_update_time = [time.time()]
            min_update_interval = 0.1  # 100ms minimum between updates
            
            # CPU processing - use more workers for I/O-intensive hash calculation
            if files_to_full_hash:
                # Batch I/O optimization: Pre-fetch next batch of files while processing current batch
                # This overlaps I/O with computation, reducing total processing time
                prefetch_batch_size = min(50, len(files_to_full_hash))
                if len(files_to_full_hash) > prefetch_batch_size:
                    # Prefetch next batch in background
                    next_batch = files_to_full_hash[prefetch_batch_size:prefetch_batch_size * 2]
                    self._prefetch_files_batch(next_batch, max_workers=min(8, self.hash_workers))
                
                # Keep only a bounded number of hash tasks in flight. This avoids creating
                # tens of thousands of Future objects and prevents overwhelming disk I/O.
                max_inflight = max(self.hash_workers * 6, 64)
                with ThreadPoolExecutor(max_workers=self.hash_workers) as executor:
                    file_iter = iter(files_to_full_hash)
                    inflight = {}

                    def submit_hash_task() -> bool:
                        try:
                            file_path = next(file_iter)
                        except StopIteration:
                            return False
                        if self.scan_cancelled:
                            return False
                        inflight[executor.submit(self.calculate_file_hash, file_path)] = file_path
                        return True

                    for _ in range(min(max_inflight, len(files_to_full_hash))):
                        if not submit_hash_task():
                            break

                    processed_count = 0
                    prefetch_trigger = prefetch_batch_size

                    while inflight:
                        if self.scan_cancelled:
                            executor.shutdown(wait=False, cancel_futures=True)
                            return

                        done, _pending = wait(frozenset(inflight.keys()), timeout=0.25, return_when=FIRST_COMPLETED)
                        if not done:
                            continue

                        for future in done:
                            file_path = inflight.pop(future, None)
                            try:
                                file_hash = future.result()
                                if file_hash:
                                    hash_groups[file_hash].append(file_path)
                            except Exception as e:
                                logger.debug(f"Hash calculation error {file_path}: {e}")
                            
                            processed += 1
                            processed_count += 1
                            self.files_scanned = processed
                            
                            # Trigger prefetch of next batch when we've processed enough files
                            if self._file_prefetch_enabled and processed_count >= prefetch_trigger and processed < len(files_to_full_hash):
                                # Prefetch next batch in background
                                next_start = processed
                                next_end = min(next_start + prefetch_batch_size, len(files_to_full_hash))
                                if next_start < len(files_to_full_hash):
                                    next_batch = files_to_full_hash[next_start:next_end]
                                    self._prefetch_files_batch(next_batch, max_workers=min(8, self.hash_workers))
                                prefetch_trigger += prefetch_batch_size
                            
                            # Update progress with throttling
                            current_time = time.time()
                            should_update = (
                                processed % progress_update_interval == 0 or 
                                processed == self.total_files or
                                (current_time - last_update_time[0]) >= min_update_interval
                            )
                            
                            if should_update:
                                # Calculate phase progress (0.0-1.0) for current phase only
                                phase_progress = processed / self.total_files if self.total_files > 0 else 0.0
                                # Pass phase progress (0.0-1.0) instead of overall progress
                                self.progress_callback(phase_progress)
                                self.status_callback(f"{phase_num}/{total_phases} Scanning: Comparing file {processed:,}/{self.total_files:,}")
                                last_update_time[0] = current_time

                            while len(inflight) < max_inflight and submit_hash_task():
                                pass
            
            # Filter duplicate groups (without ORB verification first)
            # For multi-algorithm hash, use hamming distance comparison instead of exact match
            duplicate_groups = {}
            
            if self.use_multi_hash:
                # Multi-algorithm hash: Use hamming distance with voting mechanism
                # This reduces false positives by requiring multiple algorithms to agree
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Grouping duplicates by similarity...")
                duplicate_groups = self._group_by_similarity_multi_hash(hash_groups, skip_orb_verification=True)
            elif self.use_imagehash:
                # Single perceptual hash still has to allow a small Hamming distance.
                # Exact string equality misses resized and recompressed copies.
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Grouping similar images...")
                duplicate_groups = self._group_by_similarity_single_hash(hash_groups)
            else:
                # MD5: identical hashes are identical files
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Grouping duplicates...")
                
                for hash_val, files in hash_groups.items():
                    if len(files) > 1:
                        unique_files = list(dict.fromkeys(files))
                        if len(unique_files) > 1:
                            duplicate_groups[hash_val] = unique_files
            
            if self.use_imagehash:
                duplicate_groups = self._split_unconfirmed(
                    duplicate_groups,
                    self._looks_identical,
                    self.max_workers,
                    lambda done, total: self._report_scan_progress(
                        phase_num, total_phases, done / total,
                        f"Checking that {done:,}/{total:,} matches really look the same...",
                    ),
                )
            
            # Phase 5 (or 4): ORB Verification (if enabled)
            if self.opencv_verification_method:
                phase_num = total_phases  # ORB verification is the last phase
                self.progress_callback(0.0)
                self.status_callback(f"{phase_num}/{total_phases} Scanning: Verifying duplicates with {self.opencv_verification_method.upper()}...")
                logger.debug(f"DEBUG: Starting ORB verification phase for {len(duplicate_groups)} groups")
                if self.opencv_verification_method == "embedding":
                    embedding_paths = []
                    for grouped_files in duplicate_groups.values():
                        for file_path in grouped_files:
                            if self.is_image_file(file_path):
                                embedding_paths.append(file_path)
                    self._precompute_embeddings(embedding_paths)
                
                method = self.opencv_verification_method
                duplicate_groups = self._split_unconfirmed(
                    duplicate_groups,
                    lambda a, b: self._verify_similarity_opencv("", "", [a], [b], method=method),
                    min(4, self.max_workers),
                    lambda done, total: self._report_scan_progress(
                        phase_num, total_phases, done / total,
                        f"Verifying {done:,}/{total:,} pairs with {method.upper()}...",
                    ),
                )
                self.progress_callback(1.0)
            
            if self.scan_cancelled:
                return
            
            # Each exact group rejoins through the file that stood in for it.
            duplicate_groups = merge_overlapping_groups(duplicate_groups, exact_duplicate_groups)
            
            # Merge RAW/JPEG pairs based on timestamp correlation
            if self.use_imagehash:
                groups_before_merge = len(duplicate_groups)
                duplicate_groups = self._merge_raw_jpeg_by_timestamp(duplicate_groups)
                groups_after_merge = len(duplicate_groups)
                if groups_before_merge != groups_after_merge:
                    logger.debug(f"DEBUG: RAW/JPEG merge: {groups_before_merge} -> {groups_after_merge} groups ({groups_before_merge - groups_after_merge} merged)")

            self._flush_cache_writes()
            
            # Debug: Count groups by file type
            image_groups = 0
            video_groups = 0
            other_groups = 0
            total_files_in_groups = 0
            for hash_val, files in duplicate_groups.items():
                total_files_in_groups += len(files)
                if files:
                    ext = os.path.splitext(files[0])[1].lower()
                    if ext in self.IMAGE_EXTENSIONS:
                        image_groups += 1
                    elif ext in self.VIDEO_EXTENSIONS:
                        video_groups += 1
                    else:
                        other_groups += 1
            
            # Debug: Cache statistics
            with self._phash_stats_lock:
                phash_lookups = self._phash_cache_lookups
                phash_hits = self._phash_cache_hits
                phash_misses = self._phash_cache_misses
                phash_puts = self._phash_cache_puts
                md5_lookups = self._md5_cache_lookups
                md5_hits = self._md5_cache_hits
                md5_misses = self._md5_cache_misses
                md5_puts = self._md5_cache_puts
            
            logger.debug(f"DEBUG: Found {len(duplicate_groups)} duplicate groups")
            logger.debug(f"DEBUG:   - Image groups: {image_groups}")
            logger.debug(f"DEBUG:   - Video groups: {video_groups}")
            logger.debug(f"DEBUG:   - Other groups: {other_groups}")
            logger.debug(f"DEBUG:   - Total files in groups: {total_files_in_groups}")
            logger.debug(f"DEBUG:   - use_imagehash={self.use_imagehash}, use_multi_hash={self.use_multi_hash}")
            logger.debug(f"DEBUG: Cache stats - pHash: {phash_lookups} lookups, {phash_hits} hits, {phash_misses} misses, {phash_puts} puts")
            if phash_lookups > 0:
                hit_rate = (phash_hits / phash_lookups) * 100
                logger.debug(f"DEBUG: pHash cache hit rate: {hit_rate:.1f}%")
            logger.debug(f"DEBUG: Cache stats - MD5: {md5_lookups} lookups, {md5_hits} hits, {md5_misses} misses, {md5_puts} puts")
            logger.debug(f"DEBUG: Cache DB path: {self._phash_db_path}")
            logger.debug(f"DEBUG: Hash mode - use_imagehash: {self.use_imagehash}, use_multi_hash: {self.use_multi_hash}")
            
            self.file_groups_raw = duplicate_groups
            logger.debug(f"DEBUG: Calling results_callback with {len(duplicate_groups)} groups")
            self.results_callback(duplicate_groups)
            logger.debug(f"DEBUG: results_callback completed")
            
        except Exception as e:
            logger.debug(f"Scan error: {e}")
            import traceback
            traceback.print_exc()
            self.results_callback({})
        finally:
            self._flush_cache_writes()
    
    def apply_sorting(
        self,
        file_groups: Dict[str, List[str]],
        sort_value: str,
        group_by_type: bool = False
    ) -> Dict[str, List[str]]:
        """Apply sorting to file groups."""
        def get_sort_key(item: Tuple[str, List[str]]):
            hash_val, files = item
            file_count = len(files)
            
            total_size = 0
            file_names = []
            mtimes = []
            
            for fp in files:
                stat_record = self.cached_file_stat(fp)
                if stat_record is None:
                    continue
                size_bytes, mtime = stat_record[0], stat_record[1]
                total_size += size_bytes
                mtimes.append(mtime)
                file_names.append(os.path.basename(fp).lower())
            
            type_key = ""
            if group_by_type and files:
                ext = os.path.splitext(files[0])[1].lower()
                if ext in self.IMAGE_EXTENSIONS:
                    type_key = "1_Images"
                elif ext in self.VIDEO_EXTENSIONS:
                    type_key = "2_Videos"
                elif ext in self.AUDIO_EXTENSIONS:
                    type_key = "3_Audio"
                elif ext in self.PDF_EXTENSIONS or ext in self.EPUB_EXTENSIONS:
                    type_key = "4_Documents"
                else:
                    type_key = "5_Others"
            
            if sort_value == "Count (High-Low)":
                sec_key = (-file_count, -total_size)
            elif sort_value == "Count (Low-High)":
                sec_key = (file_count, total_size)
            elif sort_value in ["Size (High-Low)", "File Size (Large-Small)"]:
                sec_key = (-total_size, -file_count)
            elif sort_value in ["Size (Low-High)", "File Size (Small-Large)"]:
                sec_key = (total_size, file_count)
            elif sort_value == "Name (A-Z)":
                sec_key = (sorted(file_names)[0] if file_names else "",)
            elif sort_value == "Name (Z-A)":
                sec_key = (sorted(file_names, reverse=True)[0] if file_names else "",)
            elif sort_value == "Newest First":
                sec_key = (-max(mtimes) if mtimes else 0,)
            elif sort_value == "Oldest First":
                sec_key = (min(mtimes) if mtimes else 0,)
            else:
                sec_key = (-file_count, -total_size)
            
            return (type_key,) + sec_key
        
        sorted_items = sorted(file_groups.items(), key=get_sort_key)
        return dict(sorted_items)
    
    def _copy_name_rank(self, file_path: str) -> int:
        """1 for a Windows or camera copy name, so the original name wins a tie."""
        stem = os.path.splitext(os.path.basename(file_path))[0].strip().casefold()
        for suffix in (" - copy", " - 複製", " - 副本", " copy", " 複製", " 副本"):
            if stem.endswith(suffix):
                return 1
        for closer, opener in ((")", "("), ("）", "（")):
            if not stem.endswith(closer):
                continue
            start = stem.rfind(opener)
            if start >= 0 and stem[start + 1:-1].isdigit():
                return 1
        return 0

    def _choose_keep_path(self, files: List[str], mode: str) -> str:
        """Pick one file even when the date, size, and resolution all match."""
        usable = [fp for fp in files if isinstance(fp, str) and fp]
        if not usable:
            return files[0]

        def rank(item: Tuple[int, str]):
            index, fp = item
            try:
                record = self.cached_file_stat(fp)
                size = mtime = created = 0.0
                if record is not None:
                    size = float(record[0])
                    mtime = float(record[1])
                    created = float(record[2]) if len(record) > 2 else mtime
                name = os.path.basename(fp).casefold()
                # Copy names lose a tie. Then a shorter path, then the name.
                penalty = self._copy_name_rank(fp)
                path_key = (len(fp), fp.casefold())
                if mode == "newest":
                    return (-mtime, -created, -size, penalty, path_key, name, index)
                if mode == "oldest":
                    return (mtime, created, -size, penalty, path_key, name, index)
                if mode == "keep_smallest":
                    return (size, mtime, created, penalty, path_key, name, index)
                width = height = 0
                if self.is_image_file(fp):
                    width, height = self._get_image_pixel_dimensions(fp)
                    width = int(width or 0)
                    height = int(height or 0)
                return (-(width * height), -width, -height, -size, -mtime, penalty, path_key, name, index)
            except Exception:
                return (float("inf"), index)

        return min(enumerate(usable), key=rank)[1]

    def _mark_other_files(self, decisions: Dict[str, bool], files: List[str], keep_path: str) -> None:
        """Mark every file except the keeper. Tied groups still mark the copies."""
        if keep_path not in files and files:
            keep_path = files[0]
        for fp in files:
            decisions[fp] = fp != keep_path

    def compute_quick_select_decisions(
        self,
        file_groups: Dict[str, List[str]],
        mode: str,
        apply_all: bool = False,
        current_page_groups: Optional[List[Tuple[str, List[str]]]] = None,
    ) -> Dict[str, bool]:
        """
        Compute quick select decisions (which files to keep/delete).
        
        Returns:
            Dict mapping file_path -> should_delete (True means mark for deletion)
        """
        decisions: Dict[str, bool] = {}
        
        # Determine scope
        if apply_all or current_page_groups is None:
            items = list(file_groups.items())
        else:
            items = current_page_groups
        
        if mode in ("newest", "oldest", "keep_smallest", "best_res"):
            # Same modified date and same size used to look like "nothing chosen".
            # One file is always kept; the other copies are marked.
            for _hash_val, files in items:
                if len(files) < 2:
                    continue
                try:
                    pool = list(files)
                    if mode == "best_res":
                        img_files = [fp for fp in files if self.is_image_file(fp)]
                        if img_files:
                            pool = img_files
                    keep_path = self._choose_keep_path(pool, mode)
                    self._mark_other_files(decisions, files, keep_path)
                except Exception:
                    logger.warning("Keep rule failed for a group; marking every copy except the first", exc_info=True)
                    self._mark_other_files(decisions, list(files), list(files)[0])

        elif mode == 'keep_raw':
            # Keep RAW file if present, only applicable when RAW and non-RAW files are mixed
            for hash_val, files in items:
                if len(files) < 2:
                    continue
                img_files = [fp for fp in files if self.is_image_file(fp)]
                if len(img_files) < 2:
                    continue
                raw_files = [fp for fp in img_files if self.is_raw_image_file(fp)]
                non_raw_files = [fp for fp in img_files if not self.is_raw_image_file(fp)]
                
                # Only process groups that have both RAW and non-RAW files
                if raw_files and non_raw_files:
                    # Keep best RAW
                    details = []
                    for fp in raw_files:
                        try:
                            stat_record = self.cached_file_stat(fp)
                            if stat_record is None:
                                continue
                            mtime = stat_record[1]
                            w, h = self._get_image_pixel_dimensions(fp)
                            maxd = int(max(w, h)) if w and h else 0
                            mind = int(min(w, h)) if w and h else 0
                            area = int(maxd * mind)
                            details.append({
                                "path": fp,
                                "area": area,
                                "maxd": maxd,
                                "mtime": mtime,
                            })
                        except Exception:
                            continue
                    if details:
                        keep = max(details, key=lambda d: (d["area"], -d["mtime"]))["path"]
                    else:
                        keep = raw_files[0]
                    # Mark all non-RAW files for deletion, keep the best RAW
                    for fp in img_files:
                        if fp in raw_files:
                            decisions[fp] = (fp != keep)  # Delete other RAW files, keep the best one
                        else:
                            decisions[fp] = True  # Delete all non-RAW files
                # If no RAW files or no mixed RAW/non-RAW, skip this group (don't make any decisions)
        
        return decisions



