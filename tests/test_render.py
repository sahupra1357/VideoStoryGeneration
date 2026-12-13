import shutil

import pytest

from src.providers.ffmpeg_provider import probe_media


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_t04_fixture_render_integrity(root):
    path = root / "output" / "CNP_T04_001" / "output" / "final_video.mp4"
    if not path.exists():
        pytest.skip("run acceptance fixture first")
    probe = probe_media(path)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    audio = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert (video["width"], video["height"], video["codec_name"], video["pix_fmt"]) == (1080, 1920, "h264", "yuv420p")
    assert audio["codec_name"] == "aac"
