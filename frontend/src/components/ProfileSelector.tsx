import { useState, type FormEvent } from "react";
import { createProfile } from "../api/client";
import type { ProfileOut } from "../types/api";
import { PlusIcon } from "./Icons";

interface ProfileSelectorProps {
  profiles: ProfileOut[];
  onSelect: (profile: ProfileOut) => void;
  onProfileCreated: (profile: ProfileOut) => void;
  onNotify: (message: string, isError?: boolean) => void;
}

function profileInitial(name: string): string {
  const trimmed = name.trim();
  return trimmed ? trimmed[0].toUpperCase() : "V";
}

function profileMetaText(profile: ProfileOut): string {
  if (profile.placement_complete) {
    return profile.review_count === 1
      ? "Calibrated · 1 review"
      : `Calibrated · ${profile.review_count.toLocaleString()} reviews`;
  }
  if (profile.review_count > 0) {
    return `Calibrating · ${profile.review_count.toLocaleString()} answered`;
  }
  return "New profile";
}

export function ProfileSelector({
  profiles,
  onSelect,
  onProfileCreated,
  onNotify,
}: ProfileSelectorProps) {
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    try {
      const created = await createProfile(trimmed);
      setNewName("");
      setCreating(false);
      onProfileCreated(created);
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Could not create profile",
        true
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="profile-picker-card" aria-label="Select user profile">
      <p className="onboarding-eyebrow">Verba·Diei</p>
      <h1 className="onboarding-title">Who&rsquo;s studying?</h1>
      <p className="onboarding-sub">
        Pick your profile to load your calibration, spaced-repetition queue, and
        settings.
      </p>

      <div className="profile-grid" role="list">
        {profiles.map((profile) => (
          <button
            key={profile.profile_id}
            type="button"
            className="profile-tile"
            role="listitem"
            onClick={() => onSelect(profile)}
          >
            <span className="profile-avatar" aria-hidden="true">
              {profileInitial(profile.name)}
            </span>
            <span className="profile-tile-info">
              <span className="profile-tile-name">{profile.name}</span>
              <span className="profile-tile-meta">
                {profileMetaText(profile)}
              </span>
            </span>
          </button>
        ))}
      </div>

      {!creating ? (
        <button
          type="button"
          className="subtle-btn profile-add-trigger"
          onClick={() => setCreating(true)}
        >
          <PlusIcon />
          <span>New profile</span>
        </button>
      ) : (
        <form className="profile-create-form" onSubmit={(e) => void handleCreate(e)}>
          <input
            type="text"
            className="text-input"
            placeholder="Profile name"
            maxLength={48}
            autoFocus
            value={newName}
            disabled={submitting}
            onChange={(e) => setNewName(e.target.value)}
          />
          <div className="profile-create-actions">
            <button
              type="submit"
              className="action-btn primary"
              disabled={!newName.trim() || submitting}
            >
              <span>{submitting ? "Creating…" : "Create & start"}</span>
            </button>
            <button
              type="button"
              className="action-btn"
              disabled={submitting}
              onClick={() => {
                setCreating(false);
                setNewName("");
              }}
            >
              <span>Cancel</span>
            </button>
          </div>
        </form>
      )}
    </section>
  );
}
