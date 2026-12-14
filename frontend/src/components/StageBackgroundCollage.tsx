import { useEffect, useMemo, useState } from "react";

interface StageBackgroundCollageProps {
  cardKey: string;
  imageUrls: string[];
  visible: boolean;
}

/**
 * Full-viewport blurred, overlapping visual-context collage rendered behind
 * the flashcard on `.app-stage`. Strictly gated on `visible` (flip-only) so
 * images are never revealed while the front of a card is facing the user.
 */
export function StageBackgroundCollage({
  cardKey,
  imageUrls,
  visible,
}: StageBackgroundCollageProps) {
  const [loadedUrls, setLoadedUrls] = useState<Record<string, boolean>>({});
  const [failedUrls, setFailedUrls] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setLoadedUrls({});
    setFailedUrls({});
  }, [cardKey]);

  const activeUrls = useMemo(() => {
    if (!visible) return [];
    return imageUrls.filter((u) => !failedUrls[u]).slice(0, 4);
  }, [visible, imageUrls, failedUrls]);

  if (!visible || activeUrls.length === 0) {
    return null;
  }

  const anyLoaded = activeUrls.some((u) => loadedUrls[u]);
  const countClass =
    activeUrls.length >= 4
      ? "count-4"
      : activeUrls.length === 3
        ? "count-3"
        : activeUrls.length === 2
          ? "count-2"
          : "count-1";

  return (
    <div
      className={`stage-collage ${countClass} ${anyLoaded ? "is-ready" : ""}`}
      aria-hidden="true"
    >
      <div className="stage-collage-canvas">
        {activeUrls.map((url, idx) => (
          <div
            key={`${cardKey}:${url}`}
            className={`stage-collage-frame frame-${idx} ${loadedUrls[url] ? "is-loaded" : ""}`}
          >
            <img
              src={url}
              alt=""
              className="stage-collage-img"
              loading="eager"
              decoding="async"
              fetchPriority="low"
              onLoad={() =>
                setLoadedUrls((prev) =>
                  prev[url] ? prev : { ...prev, [url]: true }
                )
              }
              onError={() =>
                setFailedUrls((prev) =>
                  prev[url] ? prev : { ...prev, [url]: true }
                )
              }
            />
          </div>
        ))}
      </div>
      <div className="stage-collage-scrim" />
    </div>
  );
}
