/**
 * Off-DOM image preloading, decoding, and one-shot offscreen canvas pre-blur.
 *
 * Pre-rendering a small, blurred JPEG blob off-DOM while the front face of a
 * card is displayed keeps the strict flip-only invariant (zero DOM nodes or
 * pixels painted until flip) while completely eliminating live CSS
 * `filter: blur(...)` repaint lag during the 3D card flip.
 */

const MAX_CACHE_ENTRIES = 36;
const TARGET_MAX_DIM = 320;
const BLUR_PX = 6;
const EDGE_BLEED_PX = 16;

const preblurCache = new Map<string, string>();
const inFlight = new Map<string, Promise<string | null>>();

function touchCache(originalUrl: string, blurredUrl: string): void {
  if (preblurCache.has(originalUrl)) {
    preblurCache.delete(originalUrl);
  }
  preblurCache.set(originalUrl, blurredUrl);

  while (preblurCache.size > MAX_CACHE_ENTRIES) {
    const oldest = preblurCache.entries().next().value as
      | [string, string]
      | undefined;
    if (!oldest) break;
    const [oldKey, oldVal] = oldest;
    preblurCache.delete(oldKey);
    if (oldVal !== oldKey && oldVal.startsWith("blob:")) {
      URL.revokeObjectURL(oldVal);
    }
  }
}

function loadAndDecodeImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (typeof img.decode === "function") {
        img
          .decode()
          .then(() => resolve(img))
          .catch(() => resolve(img));
      } else {
        resolve(img);
      }
    };
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob | null> {
  return new Promise((resolve) => {
    try {
      canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.78);
    } catch {
      resolve(null);
    }
  });
}

async function renderPreblurredUrl(img: HTMLImageElement): Promise<string | null> {
  const natW = img.naturalWidth;
  const natH = img.naturalHeight;
  if (!natW || !natH) return null;

  const scale = Math.min(1, TARGET_MAX_DIM / Math.max(natW, natH));
  const outW = Math.max(48, Math.round(natW * scale));
  const outH = Math.max(48, Math.round(natH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) return null;

  const supportsFilter = typeof ctx.filter === "string";
  if (supportsFilter) {
    ctx.filter = `blur(${BLUR_PX}px) saturate(1.06)`;
    // Slightly overscan draw bounds so the blur kernel never pulls dark/transparent edges
    ctx.drawImage(
      img,
      -EDGE_BLEED_PX,
      -EDGE_BLEED_PX,
      outW + EDGE_BLEED_PX * 2,
      outH + EDGE_BLEED_PX * 2
    );
    ctx.filter = "none";
  } else {
    // Universal fallback: fast 2-pass downscale -> upscale produces a soft blur
    const tiny = document.createElement("canvas");
    tiny.width = Math.max(24, Math.round(outW / 5));
    tiny.height = Math.max(24, Math.round(outH / 5));
    const tinyCtx = tiny.getContext("2d", { alpha: false });
    if (tinyCtx) {
      tinyCtx.imageSmoothingEnabled = true;
      tinyCtx.imageSmoothingQuality = "high";
      tinyCtx.drawImage(img, 0, 0, tiny.width, tiny.height);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(tiny, 0, 0, outW, outH);
    } else {
      ctx.drawImage(img, 0, 0, outW, outH);
    }
  }

  const blob = await canvasToBlob(canvas);
  if (!blob) return null;

  const blobUrl = URL.createObjectURL(blob);
  // Pre-decode the tiny blurred bitmap so first paint on flip is instantaneous
  try {
    await loadAndDecodeImage(blobUrl);
  } catch {
    // Non-fatal: still usable as an img src
  }
  return blobUrl;
}

export function getPreblurredImageUrl(originalUrl: string): string | null {
  const cached = preblurCache.get(originalUrl);
  if (!cached) return null;
  touchCache(originalUrl, cached);
  return cached;
}

export function ensurePreblurredImage(
  originalUrl: string
): Promise<string | null> {
  const cached = getPreblurredImageUrl(originalUrl);
  if (cached) {
    return Promise.resolve(cached);
  }

  const pending = inFlight.get(originalUrl);
  if (pending) {
    return pending;
  }

  const job = loadAndDecodeImage(originalUrl)
    .then(async (img) => {
      const blurred = await renderPreblurredUrl(img);
      const resolved = blurred ?? originalUrl;
      touchCache(originalUrl, resolved);
      return resolved;
    })
    .catch(() => null)
    .finally(() => {
      inFlight.delete(originalUrl);
    });

  inFlight.set(originalUrl, job);
  return job;
}

/**
 * Kick off off-DOM preloading & pre-blurring for up to 4 candidate URLs.
 * Never attaches anything to the DOM.
 */
export function preloadCardImages(urls: string[]): void {
  for (const url of urls.slice(0, 4)) {
    if (url) {
      void ensurePreblurredImage(url);
    }
  }
}
