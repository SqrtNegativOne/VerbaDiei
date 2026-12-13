interface DoneScreenProps {
  canKeepStudying: boolean;
  loading: boolean;
  onKeepStudying: () => void;
}

export function DoneScreen({
  canKeepStudying,
  loading,
  onKeepStudying,
}: DoneScreenProps) {
  return (
    <div className="calm-center">
      <h1 className="done-title">Done for today</h1>
      <div className="done-rule" />
      {canKeepStudying && (
        <button
          type="button"
          className="subtle-btn"
          disabled={loading}
          onClick={onKeepStudying}
        >
          {loading ? "Loading…" : "Keep studying"}
        </button>
      )}
    </div>
  );
}
