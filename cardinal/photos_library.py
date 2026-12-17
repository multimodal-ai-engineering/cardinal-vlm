"""Input from the macOS Photos library. Not built yet.

TODO: read the Photos library through osxphotos (MIT). Requirements when this is built:
- Read-only. Never write to the Photos library.
- Do not require Full Disk Access: work on a library the user can already read, or ask
  the user to export a folder (the current path, `cardinal index <folder>`).
- Use osxphotos metadata for capture time, media type, and the iCloud-only flag
  (`ismissing`) so preview-only items are known without guessing from file names.
- Pass `PhotoInfo.ismovie` to `media.read_info(metadata_says_video=...)`, so an
  exported still of a video is indexed as `video_preview`.
- No face or person data. Ignore osxphotos person and face fields entirely.
- No network: never trigger iCloud downloads from Cardinal.
"""


def index_photos_library(*args, **kwargs):
    raise NotImplementedError(
        "Photos library input is not built yet. Export a folder from Photos and run "
        "`cardinal index <folder>`."
    )
