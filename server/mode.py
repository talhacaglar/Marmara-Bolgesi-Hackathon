"""S18 dual-machine pipeline mode configuration (`quality` vs `safe`)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PipelineModeConfig:
    """Operational settings for Machine A (`quality`) and Machine B (`safe`)."""

    name: str  # "quality" | "safe"
    label: str
    use_video: bool
    use_profiles: bool
    refine_nose: bool
    fit_timeout_s: float
    texture_timeout_s: float
    texture_size: int
    max_video_candidates: int
    max_video_selected: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODE_PRESETS: dict[str, PipelineModeConfig] = {
    "quality": PipelineModeConfig(
        name="quality",
        label="Kalite modu (Makine A — S1+S6+S8 tam L0)",
        use_video=True,
        use_profiles=True,
        refine_nose=True,
        # Yarışmadaki 60/45 s sınırı RTX 4060 içindi; daha yavaş kartlarda hattı sessizce düşük
        # basamaklara indiriyordu. Kalite modu artık süreye değil sonuca göre çalışır.
        fit_timeout_s=3600.0,
        texture_timeout_s=3600.0,
        texture_size=2048,
        max_video_candidates=48,
        max_video_selected=15,
    ),
    "safe": PipelineModeConfig(
        name="safe",
        label="Güvenli mod (Makine B — S1+S6 hızlı güvenli hat)",
        use_video=False,
        use_profiles=True,
        refine_nose=True,
        fit_timeout_s=30.0,
        texture_timeout_s=25.0,
        texture_size=2048,
        max_video_candidates=24,
        max_video_selected=8,
    ),
}

_MODE_ALIASES: dict[str, str] = {
    "quality": "quality",
    "kalite": "quality",
    "a": "quality",
    "safe": "safe",
    "guvenli": "safe",
    "güvenli": "safe",
    "b": "safe",
}


def resolve_pipeline_mode(mode: str | None = None) -> PipelineModeConfig:
    """Resolve `quality` or `safe` mode from argument or `PIPELINE_MODE` env var."""
    raw = (mode if mode is not None else os.environ.get("PIPELINE_MODE", "quality")).strip().lower()
    if not raw:
        raw = "quality"
    canonical = _MODE_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(f"Geçersiz PIPELINE_MODE değeri: {raw!r}. Beklenen: 'quality' veya 'safe'.")

    cfg = MODE_PRESETS[canonical]
    # Allow explicit override to enable video in safe mode (e.g., Kişi 3 on Machine B)
    if canonical == "safe" and os.environ.get("SAFE_USE_VIDEO", "").strip().lower() in {"1", "true", "yes"}:
        return PipelineModeConfig(
            name=cfg.name,
            label=cfg.label,
            use_video=True,
            use_profiles=cfg.use_profiles,
            refine_nose=cfg.refine_nose,
            fit_timeout_s=cfg.fit_timeout_s,
            texture_timeout_s=cfg.texture_timeout_s,
            texture_size=cfg.texture_size,
            max_video_candidates=cfg.max_video_candidates,
            max_video_selected=cfg.max_video_selected,
        )
    return cfg
