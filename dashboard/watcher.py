from __future__ import annotations

import threading
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer


data_changed = threading.Event()


class OutputWatcher(FileSystemEventHandler):
    """Watches outputs for file changes and signals API reloads."""

    def _handle_event(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return

        src_path = Path(getattr(event, "src_path", ""))
        if src_path.suffix.lower() in {".json", ".parquet", ".csv"} or src_path.name == ".refresh_trigger":
            print(f"[Watcher] Change detected: {src_path}")
            data_changed.set()

    def on_modified(self, event: FileSystemEvent) -> None:
        self._handle_event(event)

    def on_created(self, event: FileSystemEvent) -> None:
        self._handle_event(event)

    def on_moved(self, event: FileSystemEvent) -> None:
        self._handle_event(event)


def start_watcher(path: str = "outputs") -> Observer:
    watch_path = Path(path).resolve()
    watch_path.mkdir(parents=True, exist_ok=True)

    observer = Observer()
    observer.schedule(OutputWatcher(), path=str(watch_path), recursive=False)
    observer.start()
    return observer
