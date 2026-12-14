import { useMemo, useState } from "react";
import type { CardOut, SenseOut } from "../types/api";

interface CardBackProps {
  card: CardOut;
  imageUrls: string[];
}

interface SenseGroup {
  key: string;
  parentGloss: string | null;
  items: SenseOut[];
}

const DEFAULT_EXPANDED_SENSES = 4;

function groupSenses(senses: SenseOut[]): SenseGroup[] {
  const sorted = [...senses].sort((a, b) => a.sense_order - b.sense_order);
  const groups: SenseGroup[] = [];

  for (const sense of sorted) {
    const parent = sense.parent_gloss?.trim() || null;
    if (parent) {
      const existing = groups.find((g) => g.parentGloss === parent);
      if (existing) {
        existing.items.push(sense);
      } else {
        groups.push({
          key: `parent:${sense.sense_id}`,
          parentGloss: parent,
          items: [sense],
        });
      }
    } else {
      groups.push({
        key: sense.sense_id,
        parentGloss: null,
        items: [sense],
      });
    }
  }
  return groups;
}

export function CardBack({ card, imageUrls }: CardBackProps) {
  const [expanded, setExpanded] = useState(false);
  const [loadedUrls, setLoadedUrls] = useState<Record<string, boolean>>({});
  const [failedUrls, setFailedUrls] = useState<Record<string, boolean>>({});

  const visibleImages = useMemo(
    () => imageUrls.filter((u) => !failedUrls[u]).slice(0, 4),
    [imageUrls, failedUrls]
  );

  const anyImageLoaded = visibleImages.some((u) => loadedUrls[u]);

  const sortedSenses = useMemo(
    () => [...card.senses].sort((a, b) => a.sense_order - b.sense_order),
    [card.senses]
  );

  const totalSenses = sortedSenses.length;
  const hiddenCount = Math.max(0, totalSenses - DEFAULT_EXPANDED_SENSES);
  const displayedSenses = expanded
    ? sortedSenses
    : sortedSenses.slice(0, DEFAULT_EXPANDED_SENSES);

  const groups = useMemo(() => groupSenses(displayedSenses), [displayedSenses]);

  const collageClass =
    visibleImages.length >= 4
      ? "count-4"
      : visibleImages.length === 3
        ? "count-3"
        : visibleImages.length === 2
          ? "count-2"
          : "count-1";

  return (
    <div className="card-back">
      {/* Flip-only blurred image collage + calm gradient fallback + dark scrim */}
      <div className="card-back-bg" aria-hidden="true">
        {visibleImages.length > 0 && (
          <div
            className={`collage-grid ${collageClass} ${anyImageLoaded ? "is-ready" : ""}`}
          >
            {visibleImages.map((url) => (
              <img
                key={url}
                src={url}
                alt=""
                className="collage-tile"
                loading="eager"
                decoding="async"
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
            ))}
          </div>
        )}
        <div className="card-back-scrim" />
      </div>

      {/* Dense, crisp dictionary entry */}
      <div className="card-back-content">
        <header className="dict-header">
          <div className="dict-header-main">
            <h1 className="dict-lemma">{card.display_word || card.lemma}</h1>
            <div className="dict-meta">
              {card.pos && <span className="dict-pos">{card.pos}</span>}
              {card.ipa && <span className="dict-ipa">{card.ipa}</span>}
            </div>
          </div>

          {((card.notable_forms && card.notable_forms.length > 0) ||
            (card.alt_spellings && card.alt_spellings.length > 0)) && (
            <div className="dict-forms-row">
              {card.notable_forms && card.notable_forms.length > 0 && (
                <span className="dict-forms-item">
                  <span className="dict-forms-label">Forms:</span>{" "}
                  <span className="dict-forms-values">
                    {card.notable_forms.join(" · ")}
                  </span>
                </span>
              )}
              {card.alt_spellings && card.alt_spellings.length > 0 && (
                <span className="dict-forms-item">
                  <span className="dict-forms-label">Also:</span>{" "}
                  <span className="dict-forms-values">
                    {card.alt_spellings.join(" · ")}
                  </span>
                </span>
              )}
            </div>
          )}
        </header>

        <div className="dict-scroll">
          <ol className="sense-list">
            {groups.map((group, groupIdx) => {
              const isNested =
                group.parentGloss !== null &&
                (group.items.length > 1 ||
                  group.items[0]?.gloss.trim() !== group.parentGloss);

              if (!isNested) {
                const sense = group.items[0];
                return (
                  <li key={group.key} className="sense-item">
                    <span className="sense-num">{groupIdx + 1}.</span>
                    <div className="sense-body">
                      <div className="sense-gloss">
                        {sense.tags.length > 0 && (
                          <span className="sense-tags">
                            {sense.tags.slice(0, 3).map((tag) => (
                              <span key={tag} className="sense-tag">
                                {tag}
                              </span>
                            ))}
                          </span>
                        )}
                        {sense.gloss}
                      </div>
                      {sense.example_sentence && (
                        <blockquote className="sense-example">
                          {sense.example_sentence}
                        </blockquote>
                      )}
                    </div>
                  </li>
                );
              }

              return (
                <li key={group.key} className="sense-group">
                  <div className="sense-item">
                    <span className="sense-num">{groupIdx + 1}.</span>
                    <div className="sense-parent-gloss">
                      {group.parentGloss}
                    </div>
                  </div>
                  <ul className="subsense-list">
                    {group.items.map((sub) => (
                      <li key={sub.sense_id} className="subsense-item">
                        <div className="subsense-gloss">
                          {sub.tags.length > 0 && (
                            <span className="sense-tags">
                              {sub.tags.slice(0, 3).map((tag) => (
                                <span key={tag} className="sense-tag">
                                  {tag}
                                </span>
                              ))}
                            </span>
                          )}
                          {sub.gloss}
                        </div>
                        {sub.example_sentence && (
                          <blockquote className="sense-example">
                            {sub.example_sentence}
                          </blockquote>
                        )}
                      </li>
                    ))}
                  </ul>
                </li>
              );
            })}
          </ol>

          {hiddenCount > 0 && (
            <button
              type="button"
              className="senses-toggle-btn"
              onClick={(e) => {
                e.stopPropagation();
                setExpanded((v) => !v);
              }}
            >
              {expanded
                ? "Show fewer senses"
                : `Show ${hiddenCount} more ${hiddenCount === 1 ? "sense" : "senses"}`}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
