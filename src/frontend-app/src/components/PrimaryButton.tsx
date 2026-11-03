interface Props {
  label: string;
  disabled?: boolean;
  busy?: boolean;
  onClick: () => void;
}

export interface Stage {
  status: 'gating' | 'reading' | 'matching';
  label: string;
}

const GATE_MS = 1000;

/**
 * There is no streaming from the backend, so the stage shown on the button is
 * driven by the time the request has been running: a short gate check first,
 * then reading until 80% of the estimate, then matching.
 */
export function workingStage(elapsedMs: number, menuCount: number, estimateMs = 6000): Stage {
  if (elapsedMs < GATE_MS) return { status: 'gating', label: 'Checking photos…' };
  if (elapsedMs < estimateMs * 0.8) {
    const n = Math.max(1, menuCount);
    return { status: 'reading', label: `Reading ${n} ${n === 1 ? 'menu' : 'menus'}…` };
  }
  return { status: 'matching', label: 'Matching…' };
}

export default function PrimaryButton({ label, disabled = false, busy = false, onClick }: Props) {
  return (
    <button
      type="button"
      className="primary"
      disabled={disabled && !busy}
      aria-busy={busy || undefined}
      aria-disabled={busy || undefined}
      onClick={() => {
        if (!busy && !disabled) onClick();
      }}
    >
      {label}
    </button>
  );
}
