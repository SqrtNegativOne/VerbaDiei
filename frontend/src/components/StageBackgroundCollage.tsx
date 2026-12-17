import { useEffect, useMemo, useState } from "react";
import {
  ensurePreblurredImage,
  getPreblurredImageUrl,
} from "../utils/imagePreblur";

interface StageBackgroundCollageProps {
  cardKey: string;
  imageUrls: string[];
  visible: boolean;
}

const FLIP_FADE_DELAY_MS = 120;

/**
 * Full-viewport pre-blurred ambient collage rendered behind the flashcard on
 * `.app-stage`. Strictly gated on `visible` (flip-only) so images are never
 * rendered while the front face is showing. Images are pre-blurred off-DOM
 * into lightweight bitmaps so the browser performs zero runtime CSS blur and
 * transitions only compositor `opacity` after the 3D flip starts.
 */
export function StageBackgroundCollage({
  cardKey,
  imageUrls,
  visible,
}: StageBackgroundCollageProps) {
  const [resolvedMap, setResolvedMap] = useState<Record<string, string>>({});
  const [failedUrls, setFailedUrls] = useState<Record<string, boolean>>({});
  const [delayElapsed, setDelayElapsed] = useState(false);

  const limitedUrls = useMemo(
    () => (visible ? imageUrls.slice(0, 4) : []),
    [visible, imageUrls]
  );

  // Delay collage fade-in slightly so the initial 3D card flip runs unimpeded
  useEffect(() => {
    setDelayElapsed(false);
    if (!visible || limitedUrls.length === 0) {
      return;
    }
    const timer = window.setTimeout(() => {
      setDelayElapsed(true);
    }, FLIP_FADE_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [cardKey, visible, limitedUrls.length]);

  // Resolve pre-blurred URLs (usually already warm in memory from front-face preload)
  useEffect(() => {
    if (!visible || limitedUrls.length === 0) {
      return;
    }

    let cancelled = false;
    const immediate: Record<string, string> = {};
    const missing: string[] = [];

    for (const url of limitedUrls) {
      const cached = getPreblurredImageUrl(url);
      if (cached) {
        immediate[url] = cached;
      } else {
        missing.push(url);
      }
    }

    if (Object.keys(immediate).length > 0) {
      setResolvedMap((prev) => ({ ...prev, ...immediate }));
    }

    for (const url of missing) {
      void ensurePreblurredImage(url).then((blurredUrl) => {
        if (cancelled) return;
        if (blurredUrl) {
          setResolvedMap((prev) =>
            prev[url] === blurredUrl ? prev : { ...prev, [url]: blurredUrl }
          );
        } else {
          setFailedUrls((prev) => (prev[url] ? prev : { ...prev, [url]: true }));
        }
      });
    }

    return () => {
      cancelled = true;
    };
  }, [cardKey, visible, limitedUrls]);

  if (!visible || limitedUrls.length === 0) {
    return null;
  }

  const readyItems = limitedUrls
    .filter((u) => !failedUrls[u])
    .map((u) => ({
      orig: u,
      src: resolvedMap[u] ?? getPreblurredImageUrl(u),
    }))
    .filter((item): item is { orig: string; src: string } => Boolean(item.src));

  if (readyItems.length === 0) {
    return null;
  }

  const countClass =
    readyItems.length >= 4
      ? "count-4"
      : readyItems.length === 3
        ? "count-3"
        : readyItems.length === 2
          ? "count-2"
          : "count-1";

  return (
    <div
      className={`stage-collage ${countClass} ${delayElapsed ? "is-ready" : ""}`}
      aria-hidden="true"
    >
      <div className="stage-collage-canvas">
        {readyItems.map((item, idx) => (
          <div
            key={`${cardKey}:${item.orig}`}
            className={`stage-collage-frame frame-${idx}`}
          >
            <img
              src={item.src}
              alt=""
              className="stage-collage-img"
              decoding="async"
              onError={() =>
                setFailedUrls((prev) =>
                  prev[item.orig] ? prev : { ...prev, [item.orig]: true }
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
